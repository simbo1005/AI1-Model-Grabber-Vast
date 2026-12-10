# SNN KRAST and FaceSwap / SeedVR2

The SNN KRAST tile installs the original image-generation stack and the resources
referenced by `FaceSwap_WIPtestedSeedVR.json` in your private `custom_wf` repository.
The uploaded workflow is never edited or redistributed by this installer.

SNN KRAST setup installs the pinned **comfyui-dsocr-bbox** package and its
`requirements.txt` in ComfyUI's Python environment. It also installs
**Garment Text Mask (filtered OCR)** from the DSNN De-AI stack directly into
`custom_nodes/garment_text_mask.py`. Setup checks their node IDs after restart.
When connecting RapidOCR Detect Text to the garment node, pass the current
image's detection record or its `detections` array. The detector wraps those
records in a batch array, even for one image.

The pinned Radiance override sets Pillow's image-size warning threshold to
250,000,000 pixels when `radiance/film/camera.py` loads.

Keep the default checkboxes selected: **41 resources, approximately 101.3 GB**.
These include full BF16 KRAST, Krea2 Engineer BF16, Qwen3-VL 8B BF16, the exact
RedQW FP8 model, Qwen 2.1 VAE and Fun ControlNet Union, the enabled workflow LoRAs,
Florence-2-base, SAM2 Small, Depth Anything Large, SeedVR2 3B FP16 and its FP16 VAE.
The original image-generation/vision resources remain available as well.
No model is replaced by a smaller quantization.

## Downloads and credentials

39 resources use the existing official `hf download` path, with Xet high
performance and the existing range settings. All HF URLs pin a repository commit
and all resources have size/SHA-256 checks. Depth's Transformers cache is seeded
from the verified CLI downloads so its first execution does not download again.
Florence's tokenizer/config files and SAM2 weights are installed ahead of time.

Set `HF_TOKEN` in your template for the private `simbo926/rmdl` LoRA. Set
`CIVITAI_TOKEN` for the existing RedQW model and companion Civitai LoRA. An exact
HF mirror of those two Civitai files has not been verified; the available HF
RedQW candidate has a different hash and precision and is not substituted.
Civitai files use aria2 with up to eight parallel connections, persistent resume
piece maps and live received-byte/speed counters. Size and SHA-256 are verified
before the model is installed. `LAUNCHER_CIVITAI_CONNECTIONS=1` selects a
single-connection baseline; values are capped at 16. The Hugging Face CLI/Xet
path is unchanged. Actual throughput still depends on the host-to-CDN route,
source limits and local storage.

Credentials are never written into source or image layers.

## Nodes and versions

SNN KRAST setup applies the upstream [RelayVSR window-attention fix](https://github.com/Comfy-Org/comfy-kitchen/pull/377)
to Comfy Kitchen 0.2.41 and 0.2.42 in ComfyUI's Python environment. A startup
check reapplies it if that package is reinstalled. Comfy Kitchen 0.2.43 already
includes the correction. On an existing instance, refresh the launcher and run
**SNN KRAST → Install selected** to install the check.

On the pinned ComfyUI revision, SNN KRAST also installs the DSNN full-frame
photo decoder. Large single-image 4× RelayVSR jobs on CUDA compute each layer's
conditioning once and release it after use. Attention still uses the entire
image. Existing LC detail settings and downstream workflow connections apply.
The ComfyUI log reports `DSNN RelayVSR: full-frame photo decode` when this path
runs. ComfyUI loads the extension on startup after installation.

The installer pins ComfyUI to `989d93d0d968e704c589ce0146bb18c77f6b50cc` for this
tile and verifies all **62 distinct node types** referenced by the uploaded graph.
It installs 16 pinned node packages including KJNodes, BatchFolderTools, Florence2, SAM2,
LayerStyle, Easy Use, controlnet_aux, Custom Scripts and SeedVR2, together with
rgthree, the original sampler, LC nodes and Bond Node Suite. ExifTool is provided
by `libimage-exiftool-perl`.

KJNodes is installed with its frontend extensions, including Set/Get nodes. Setup
also verifies `ImageResizeKJv2`, `GetImageSizeAndCount` and `ImageBatchMulti` in the
running server. Frontend-only Set/Get nodes are not part of the API export.

Node/core dependency installs constrain Torch, torchvision, torchaudio, torchcodec,
numpy, SageAttention and Triton to protect the native CUDA ABI. The original
sampler and caption selector are fetched from the reviewed, checksum-pinned
8.8 KB public image layer. LC Vision's reviewed installer uses its prebuilt wheel
without replacing Torch or compiling llama.cpp on your rented GPU.

## SageAttention 2 before startup

Use the new **Vast `1.4-test` / RunPod `2.4-test` image**, not just an auto-updated
launcher inside an older image. Docker builds SageAttention 2.2.0 from immutable
upstream source for SM 80, 86, 89, 90 and 120 (Ampere, Ada, Hopper and Blackwell).
The build checks CUDA development headers before compiling, reuses Torch’s
library headers, and extracts only missing headers without replacing runtime
CUDA libraries. The compiled wheel is cached before the separate import checks.
The source archive is SHA-256 pinned; Hopper kernels use the reviewed
Hopper-only compilation target fix also used by Comfy-Org's wheel builds.

Before ComfyUI starts, its own Python checks the wheel's Python/Torch/CUDA/C++ ABI,
imports all CUDA extensions, and executes small FP16/BF16 GPU kernel checks against
PyTorch SDPA. A missing wheel in an existing venv is installed from the image,
with `--no-index --no-deps`; there is no runtime source compilation or download.
ComfyUI starts with `--use-sage-attention`. On cores that support it,
`--disable-cuda-graphs` prevents the stale-output replay path reported in
[SageAttention issue 393](https://github.com/thu-ml/SageAttention/issues/393).
A small DSNN prestartup guard reapplies this setting before compiler
initialization on Manager reboots too. Before warmup, setup checks
`/dsnn/attention` to confirm that the running ComfyUI really has SageAttention
2.2.0 enabled and CUDA graphs disabled. A missing/inactive guard fails readiness.
The workflow's explicit SeedVR2 SDPA
selection is preserved.

## Automatic warmup

After downloads, node installation, restart and registration checks, setup runs
four small scratch jobs: Florence/SAM2/depth, SeedVR2, Qwen 2.1/ControlNet and KRAST.
They upload a uniquely named neutral image to ComfyUI’s temporary directory,
then use 512-pixel test inputs, one sampling step,
fixed test seeds and the selected workflow LoRAs. Their outputs go only to
ComfyUI's temporary preview directory. Your saved graph, prompts, photos,
resolution, model precision, sampler settings and output directory are unchanged.

Warmup waits for real execution completion. It skips a busy queue, reports failures,
and cancellation removes/interrupts only its own prompt ID. It never clears the
user's queue or history. `warmup_status` is available in `/api/status`; set
`LAUNCHER_WARMUP=0` to disable this optional preparation. Restarting ComfyUI loses
resident models, so installation must finish its warmup again after a restart.

Warmup shifts some initialization work into setup. A 32 GB GPU cannot retain all
of these models at once; later model offloading/reloading and shape-specific
compilation can still occur. CPU CI validates builds and controls; actual GPU
execution is checked on deployment and is not implied by a successful image build.

## Your workflow inputs

Get the original graph from your private
[custom_wf repository](https://github.com/simbo1005/custom_wf/blob/main/FaceSwap_WIPtestedSeedVR.json).
Supply its two reference photos and the `input/tasca` folder yourself; the
installer never fabricates replacements for those private inputs.

Disabled LoRA slots are not required for execution. Exact sources for
`MysticXXX_KREA2_v1.safetensors`, `NaturallySaggingBreasts.safetensors`,
`HORNY AMATEUR LORA.safetensors` and `Krea2_Realistic_Skin_Texture.safetensors`
have not been resolved and are not substituted or enabled.

The source graph has `SeedVR2LoadDiTModel` node 4559's `cache_model` set to the
string `"sdpa"`; its pinned node schema expects a boolean. ComfyUI's validator
coerces a nonempty string to `true`, so this enables model caching rather than
causing a validation rejection. At your request the original is kept unchanged.
The separate scratch warmup uses `false` for its own job to avoid retaining the
upscaler on the GPU before warming the diffusion models.


## Publishing launcher-only changes

The publishing workflow accepts an optional `runtime_base` containing a digest
from this image's own Docker Hub repository. This reuses the tested native
Torch/SageAttention layers and replaces only launcher/catalog files. A full
build remains the default for native dependency or startup-script changes.
The immutable base is validated before building; provider entrypoints, native
libraries and wheel fingerprints are inherited unchanged.
