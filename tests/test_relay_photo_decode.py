"""Numerical checks when a pinned ComfyUI + Torch installation is on PYTHONPATH."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("comfy", reason="Requires native ComfyUI")
from comfy import model_management as mm, ops, utils
from comfy.ldm.wan import model_vsr

from launcher import relay_photo_decode as photo


@pytest.mark.parametrize("detail", [0.5, 1.0])
def test_full_frame_matches_reference_and_preserves_output_buffer(monkeypatch, detail):
    # Input dimensions force replication padding and cropping; small token
    # chunks exercise both FFN chunk boundaries and output-row boundaries.
    monkeypatch.setattr(photo, "TOKEN_CHUNK", 32)
    monkeypatch.setattr(model_vsr.RelayFlash, "decode", model_vsr.RelayFlash.decode)
    monkeypatch.setattr(model_vsr.RelayFlash, "decode_frame", model_vsr.RelayFlash.decode_frame)
    model = model_vsr.RelayFlash(4, dim=64, num_heads=1, kv_groups=1,
                                depth=2, hidden_dim=128, head_dim=128).eval()
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(715)
        # ComfyUI normally loads all parameters from the weight file.
        for p in model.parameters():
            p.uniform_(-0.15, 0.15)
        image = torch.rand(1, 39, 51, 3)
        z = torch.randn(1, 48, 1, *model_vsr.relay_latent_size(39, 51, 4))
        ref = model.decode(z, image, detail=detail)
        assert photo.install(model_vsr, mm, utils, ops)
        assert photo.install(model_vsr, mm, utils, ops)
        assert not photo._eligible(model, z, image)
        assert torch.equal(model.decode(z, image, detail=detail), ref)
        with patch.object(photo, "_eligible", return_value=True):
            buffer = torch.empty_like(ref)
            result = model.decode(z, image, output_buffer=buffer, detail=detail)
        assert result is buffer
        torch.testing.assert_close(result, ref, rtol=0, atol=2e-6)


def test_targets_large_cuda_photos_only():
    model = SimpleNamespace(upscale_factor=4)
    image = torch.empty(1, 1, 1, 3)
    x = SimpleNamespace(device=torch.device("cuda"), ndim=5, shape=(1, 48, 1, 864, 648))
    with torch.inference_mode():
        assert photo._eligible(model, x, image)
        assert not photo._eligible(model, x, None)
        assert not photo._eligible(model, x, image.expand(2, -1, -1, -1))
        x.shape = (1, 48, 1, 32, 32)
        assert not photo._eligible(model, x, image)
        x.shape = (1, 48, 1, 864, 648)
        model.upscale_factor = 2
        assert not photo._eligible(model, x, image)
        model.upscale_factor = 4
        model.decode_frame = lambda *args: None  # Unknown third-party override.
        assert not photo._eligible(model, x, image)


def test_oom_retries_with_reference_and_preserves_window_edges(monkeypatch):
    # More than a full attention window high, cropped at right and bottom.
    # Force both GPU OOM branches deterministically, even on a CPU-only runner.
    monkeypatch.setattr(model_vsr.RelayFlash, "decode", model_vsr.RelayFlash.decode)
    monkeypatch.setattr(model_vsr.RelayFlash, "decode_frame", model_vsr.RelayFlash.decode_frame)
    model = model_vsr.RelayFlash(4, dim=64, num_heads=1, kv_groups=1,
                                depth=2, hidden_dim=128, head_dim=128).eval()
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(719)
        for param in model.parameters():
            param.uniform_(-0.15, 0.15)
        image = torch.rand(1, 237, 43, 3)
        z = torch.randn(1, 48, 1, *model_vsr.relay_latent_size(237, 43, 4))
        ref = model.decode(z, image, detail=0.5)
        assert photo.install(model_vsr, mm, utils, ops)
        monkeypatch.setattr(photo, "_eligible", lambda *args: True)
        decode_in_bands = photo._decode_in_bands
        sizes = []

        def retry(*args):
            assert args[2] is image
            sizes.append(args[-2])
            if len(sizes) == 1:
                raise mm.OOM_EXCEPTION("simulated OOM")
            return decode_in_bands(*args)

        monkeypatch.setattr(photo, "_decode_in_bands", retry)
        buffer = torch.full_like(ref, torch.nan)
        with patch.object(photo, "_decode_photo", side_effect=mm.OOM_EXCEPTION("simulated OOM")):
            result = model.decode(z, image, output_buffer=buffer, detail=0.5)
        assert sizes == [48, 12]
        assert result is buffer
        torch.testing.assert_close(result, ref, rtol=0, atol=2e-6)
        with patch.object(photo, "_decode_photo", side_effect=ValueError("test error")):
            with pytest.raises(ValueError, match="test error"):
                model.decode(z, image)
        assert sizes == [48, 12]
        with patch.object(photo, "_decode_photo", side_effect=mm.OOM_EXCEPTION("first")), \
                patch.object(photo, "_decode_in_bands", side_effect=mm.OOM_EXCEPTION("last")):
            with pytest.raises(RuntimeError, match="12-row decoding") as exhausted:
                model.decode(z, image)
        assert not mm.is_oom(exhausted.value)  # Prevent ComfyUI's reference-dropping retry.
        assert isinstance(exhausted.value.__cause__, mm.OOM_EXCEPTION)
