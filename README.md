# dsnn AI1 Model Grabber for Vast.ai

## MAGI-2 Studio — Testing

Use **MAGI-2 Studio → Install selected** on a grabber image with the isolated runtime bridge. The launcher can fetch this tile from `main` when `LAUNCHER_AUTO_UPDATE=1`. Finish any queued jobs first. MAGI-2 runs its own ComfyUI, Python 3.12 and PyTorch 2.11 CUDA 13 environment. It shares the model, input and output folders with the native installation. MiniMax keeps its own environment. Only one isolated worker can be active at a time.

- Target an RTX 5090 with driver 580 or newer, at least 64 GB system RAM and 380 GB of fast local NVMe space. The models total 304.3 GB (283.4 GiB). The launcher checks free space, dependencies and GPU support before the large downloads. A slow disk can make each sampling step take longer.
- Keep all five bundles selected for the nine original workflows and three RefMods workflows. The launcher uses the Hugging Face CLI and checks all 68 files against their SHA-256 values. Leaving out the Wan VAE installs only the text workflow. Uncheck other bundles only if their files are already installed. An install preserves edited workflows.
- Open **ComfyUI → Workflows → MAGI-2 Studio**. Start with **02 Draft · 480p** to check your photo and prompt. Use **01 Reference photo · 5090 720p** for a five-second 1280 × 720 clip at 25 fps. Select your photo in the upload node before queuing. Use **06 First frame to video** when the photo must be the opening frame. Other presets cover 512p, portrait, text, multiple photos, video and audio references.
- The installer tests SageAttention on the GPU. If that check fails it sets the generated workflows to PyTorch attention. The [node author](https://github.com/Hearmeman24/Magi2-ComfyUI-HmAI/tree/09e91e2ac0f0a3610e6f09506319aebef03f9363) reports that the 720p preset needs about 28 GB of free VRAM. Release other models before queuing.

MAGI-2 is for **non-commercial use only** under the [MAGI Model Community License](https://github.com/Hearmeman24/Magi2-ComfyUI-HmAI/blob/09e91e2ac0f0a3610e6f09506319aebef03f9363/LICENSE).

### Using RefMods

Keep the **Wan 2.2 VAE** bundle checked. Running **Install selected** again verifies existing models and adds [Hearmeman’s RefMods](https://github.com/Hearmeman24/MAGI-2-RefMods/tree/fbebb5ff53c5da42aa6c9e6f0564be870ae42b86) to MAGI-2 Studio. No extra model weights or LoRA training are needed.

1. Open **ComfyUI → Workflows → MAGI-2 Studio → RefMods**. Choose **Create from photo upload** for one image. For several photos of the same person, put them in `ComfyUI/input/refmod_images/` and open **MAGI-2 RefMod - Create**. Use a separate input folder for each person.
2. Enter a unique name such as `alex`, leave **Save** enabled and run once. Reusing the same name and subfolder replaces the previous file. Full Reference keeps more detail. Compressed Reference uses fewer tokens.
3. Open **MAGI-2 - RefMods - Custom Prompt**, press **R** to refresh and select `people/alex`. Replace `<zara>` in the example prompt with `<alex>`. The loader accepts up to eight characters with separate strengths. Begin with one at 1.0.
4. Choose the resolution, aspect ratio and duration. For the 5090 preset settings, choose 720p and 16:9, then set the sampler to 25 fps, 5 seconds and 16 steps. Start at 480p if memory is tight.

RefMods are experimental. Files in `ComfyUI/models/magi2_refmods/people/` **contain the photos**. Keep them private and back them up before deleting your instance. To reuse one on a new instance, copy the file to the same folder and refresh the list. MiniMax H3 RefMods use a different file format.

### Guide MAGI-2 with a source video

Leave **Wan 2.2 VAE** selected and run **Install selected**. Open **ComfyUI → Workflows → MAGI-2 Studio**. Both motion workflows use the existing MAGI-2 models.

- **10 Motion · photo + video** takes an appearance photo (`figure_1`) and a driving clip (`video_1`). The photo can have a different pose from the first frame.
- **11 Motion · RefMod + video** takes the clip and a saved MAGI-2 character. Pick the entry in the loader, then change `<alex>` in the prompt to the character's saved name. Keep the angle brackets. The workflow expands it to the character's reference photos.

Choose a continuous shot. Set **start_time** in **Video Slice** and set **Seconds** to a duration available in the clip, from 2 to 30 seconds. This single value sets both the reference window and the requested output duration. The model rounds to a supported frame count. Try 5 seconds at 896 × 512 and 25 fps first. For portrait, swap width and height in the sampler. Describe the key actions in order. A reference can also influence the scenery, camera and sound. Silent video is supported. The output audio is generated.

[HmAI preprocesses reference video at 12.5 fps](https://github.com/Hearmeman24/Magi2-ComfyUI-HmAI/blob/09e91e2ac0f0a3610e6f09506319aebef03f9363/backend/references.py#L562-L572). The clip guides action and timing. Exact poses, identity and frame alignment can drift. Shorten complex shots and lower the resolution if memory is tight.

## MiniMax H3 RefMod Studio

Run **Install selected** on **MiniMax H3** or **MiniMax H3 V2**. Keep the tile's Ref2VA model, Qwen encoder and both H3 VAEs selected for all five workflows. The launcher checks [the pinned H3 pack](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod/tree/22ca77e247375dd47fc7340286b5f391887d3410) in the running worker and installs workflows for the models it sees. The original tile and V2 use different model filenames.

1. Open **ComfyUI → Workflows → MiniMax H3 → RefMod Studio**. Choose **01** for one photo, **02** for up to eight images in `ComfyUI/input/h3_refmod_images/`, **03** for one video in `ComfyUI/input/h3_refmod_video/` or **04** to upload audio. The video preset samples up to 49 frames.
2. Enter a unique name in the extraction node before running. Reusing the same name can overwrite your earlier save. Start with **Full Reference** for detail. **Compressed Reference** reduces the reference token count and can change likeness.
3. Refresh the model lists with **R**. Open **05 Generate with RefMods**, select a saved reference in **mod_1**, adjust the prompt and run. The loader accepts up to eight entries. Each strength controls one entry and retention scales the whole bundle. The default uses 20 Euler steps with no turbo LoRA.

Back up `ComfyUI/models/refmods/` before releasing the instance. H3 and MAGI-2 use separate RefMod formats and folders. Keep personal references private.

## SNN Prism Studio

Select **SNN Prism Studio → Install selected**. The default 18 files total about 66.3 GB of models and configuration. Allow additional disk space for the isolated CUDA 13 environment, input clips and outputs. A 32 GB RTX 5090 with driver 580 or newer and at least 64 GB system RAM is the target. Leave model offloading enabled. The installer uses the existing Hugging Face CLI path with pinned revisions and SHA-256 checks. No weights or tokens are embedded in the image.

Review the [MiniMax H3 licence](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) and the terms for each model before installation. Only process footage, voices and photographs you have permission to use.

After verification, open **ComfyUI → Workflows → SNN Prism**. Start with **01 Reference to Video** for photographs or **02 Replace Person** for source footage. Select your own inputs before queuing. Workflows 03–06 handle mask review, small face repair, finishing with RelayVSR and RIFE, and cast repair. Workflow 07 is the [Kandinsky 6 SR](https://github.com/kandinskylab/kandinsky-video-sr/tree/7bbb6024f9a06b34d40103fc11df562a96e2c03f/comfyui) example. The eight Kandinsky files toggle together. Leave them selected for workflow 07 or the Kandinsky background option in 06.

The six Prism API exports live under `user/default/snn-prism-api` in the isolated runtime, next to the editable workflows folder. A rerun preserves edited workflows. If a custom node folder has local changes, move it aside before reinstalling. The installer also checks the 13 Prism node types, Kandinsky SR, Bond, native video nodes and OpenCV face support.

## SNN KRAST pipeline

The **SNN KRAST** tile installs the original image-generation stack plus the
FaceSwap/SeedVR2 workflow resources: **41 default-selected files, about 101 GB**.
39 resources use the existing fast HF CLI path; RedQW and its companion LoRA
use their verified Civitai sources. Set `HF_TOKEN` and `CIVITAI_TOKEN` in your
template. The installer checks all 62 workflow node types, enables the baked
SageAttention 2 backend and runs automatic scratch warmup jobs. Your uploaded
workflow is unchanged. [Setup and workflow instructions](docs/snn-krast.md).

A Vast.ai-native version of the dsnn workflow launcher. It extends Vast.ai's
official ComfyUI image and integrates the launcher with the Instance Portal,
Supervisor, JupyterLab, ComfyUI, authentication, logs, and `/workspace` layout.

## Included services

- Vast.ai Instance Portal on external port `1111`.
- dsnn Workflow Downloader on external port `3000` (internal port `13000`).
- ComfyUI on external port `8188` (internal port `18188`).
- ComfyUI API Wrapper on external port `8288`.
- JupyterLab on external port `8080`.
- Syncthing on external port `8384`.
- Automatic detection of Vast's random public port mappings.
- Direct launcher buttons for both ComfyUI and JupyterLab.

The image keeps the fast Hugging Face CLI/Xet downloader, resumable downloads,
live progress, declarative workflow catalog, custom-model queue, custom-node
installer, dependency warming, and diagnostics from the original launcher.
Workflow tiles expand into per-resource checkboxes with live selected-size totals.

## Vast.ai template

Use either public registry mirror with the same tag:

```text
Docker Hub: sdcioba/comfyui-workflow-launcher-vast:1.4-test
GHCR:       ghcr.io/simbo1005/comfyui-workflow-launcher-vast:1.4-test
```

Both references are produced by the same build. GHCR provides an alternative
network route when a Vast host has a slow path to Docker Hub, but neither
registry can guarantee faster pulls on every host.

Select **Docker ENTRYPOINT**. Leave entrypoint arguments and the on-start script
empty; the image inherits Vast.ai's native boot process.

Docker options:

```text
-p 1111:1111 -p 3000:3000 -p 8080:8080 -p 8188:8188 -p 8288:8288 -p 8384:8384 -e SERVERLESS=false -e SUPERVISOR_SKIP_PYWORKER=true -e OPEN_BUTTON_PORT=1111 -e OPEN_BUTTON_TOKEN=1 -e JUPYTER_DIR=/workspace -e DATA_DIRECTORY=/workspace
```

Use at least 80 GB of disk for Krea 2. Use 100 GB for general use and at least
150 GB for the full SNN KRAST selection and working space. No persistent volume is required.

For large image pulls and model downloads, prefer a Verified or Secure Cloud
host with at least 1,000 MB/s disk speed (2,000+ MB/s is better), at least 500
Mbps download bandwidth, and 99% or better reliability. Leave enough CPU
capacity for layer decompression and the workflow itself. These offer metrics are
selection guidelines, not speed guarantees: registry routing, host load,
decompression, and the host's existing layer cache can all change startup
time. A stopped Vast instance keeps its data but continues to incur storage
charges, so do not keep one stopped solely as an image cache.

After the instance starts, click **Open**. The Instance Portal provides links
to Workflow Downloader, ComfyUI, the API Wrapper, JupyterLab, and Syncthing.
The portal's default username is `vastai`; its password is the per-instance
Open Button token supplied by Vast.ai.

## Paths

```text
Workspace:       /workspace
ComfyUI:         /workspace/ComfyUI
Models:          /workspace/ComfyUI/models
Custom nodes:    /workspace/ComfyUI/custom_nodes
Python venv:     /venv/main
Launcher source: /opt/dsnn
```

Vast copies the baked `/opt/workspace-internal/ComfyUI` tree into
`/workspace/ComfyUI` on first boot. The launcher waits for the platform's
ComfyUI service on `127.0.0.1:18188`.

## Workflow catalog

The catalog includes 14 installers. Expand a tile to see the selected files and their total size.

- MiniMax H3 Motion Control, WAN Motion Control and Motion Control GOD Edition
- MiniMax H3, MiniMax H3 V2 and DarkDesire H3
- Krea 2 Extended, Krea2 Pro, Krea 2 Community and Image Edit
- KRQW2.1, KRAST and SNN KRAST
- Openjutsu-Genjutsu Testing

KRQW2.1 installs REDGPT FP8, Krea 2 Turbo FP8, its Civitai LoRA, Qwen3-VL
8B BF16 and 4B FP8 text encoders, Qwen Image 2.1 VAE BF16 and Krea 2 Real VAE.
Expand the tile to change the selection. Files already
installed by another preset are verified and reused. The preset updates ComfyUI
before setup and installs six pinned node packs: rgthree, Custom Scripts,
SeedVR2 Video Upscaler, Easy Use, Regeneration Gate and Bond Node Suite. The gate retains its
upstream repository and node identifiers so existing KRQW2.1 workflows load.
Set `CIVITAI_TOKEN` (or `CIVITAI_API_TOKEN`) on the instance for REDGPT and the
Civitai LoRA; without it those two files are skipped with warnings. Hugging Face
files continue to use the existing `hf download` path. This preset installs
dependencies; it does not include the product workflow JSON. SeedVR2 can download
its own upscaler weights when its node first runs; they are not among these seven
files.

Model download failures are reported as warnings while remaining files continue.
Custom-node or system-tool failures prevent a workflow from being marked ready.

Every pipeline includes Bond Node Suite, pinned to a reviewed Git commit.
ExifTool is installed as the Debian package `libimage-exiftool-perl`, together
with FFmpeg. Both are baked into new images using `apt-get`; older images install
missing tools automatically during workflow setup. The launcher checks that
`exiftool -ver` and `ffmpeg -version` work before proceeding.

Custom nodes are cloned into a temporary folder and exposed to ComfyUI only
after their pinned checkout and package initializer are present. Python
requirements use ComfyUI's configured environment and constrain its existing
Torch, TorchVision, TorchAudio, TorchCodec and NumPy versions. Retrying a manual
node install repairs requirements even when the repository is already there.

After setup, the launcher restarts ComfyUI and checks its live `/object_info`
registry for every selected node pack. SeedVR2 requires all four of its node
types; Bond requires all 26. The setup panel lists each package's verification
result. Failed installs, missing registrations and failed restarts produce an
error instead of a ready message. Transient network failures receive one retry.
The existing HF CLI transfer path is unchanged.

The initial setup waits for ComfyUI and its configured Python environment.
`COMFYUI_READY_TIMEOUT` defaults to 600 seconds; `COMFYUI_RESTART_TIMEOUT`
defaults to 300 seconds to allow custom-node imports on the first restart.

The bundled Windows installers also include Bond Node Suite. On Windows,
install ExifTool separately and add `exiftool.exe` to PATH; the `apt-get`
installation applies to the Linux RunPod and Vast templates.

Resources are grouped from their destination folder (diffusion models, LoRAs,
VAEs, text encoders, upscale models and support resources). Existing entries
are selected by default. Set `"default_selected": false` on a catalog file only
when it should be offered but not preselected. A resource belongs only to the
workflow entries that contain it, so architecture-specific additions must be
placed only in compatible pipelines. Download URLs and authentication data
remain server-side.

Krea 2 Raw is available in the Krea tile but is intentionally not preselected.
The four `simbo926/rmdl` LoRAs are hosted in a gated repository and therefore
require `HF_TOKEN`. The Apache-2.0 NiceGirls and KNP resources are mirrored with
upstream attribution at `simbo926/dsnn-krea2-resources`; other public additions
continue to use their revision-pinned original sources.

Some custom nodes expect a model inside their own directory. Catalog
`model_links` place the already-downloaded model at that private path with a
hard link when possible, falling back to a copy, so the model is not downloaded
again.

## Credentials

For gated Hugging Face models, add `HF_TOKEN` to a **private** Vast.ai template.
For other authenticated downloads, use the corresponding runtime variables:

```text
HF_TOKEN=hf_...
CIVITAI_TOKEN=...
GITHUB_TOKEN=...
```

Do not commit credentials and do not bake a personal Hugging Face token into a
public image. Environment variables and files inside a rented container are
visible to whoever controls that instance.

## Automatic launcher updates

At startup the launcher checks:

```text
LAUNCHER_GITHUB_REPO=simbo1005/AI1-Model-Grabber-Vast
LAUNCHER_GITHUB_REF=main
LAUNCHER_AUTO_UPDATE=1
```

Updates to the Python launcher, static UI, or workflow catalog therefore reach
new instances without rebuilding the image. When GitHub is unavailable, the
version baked into the image is used.

## Service management

From the Jupyter terminal or SSH:

```bash
supervisorctl status
supervisorctl restart dsnn-launcher
supervisorctl restart comfyui
supervisorctl tail -f dsnn-launcher
supervisorctl tail -f comfyui
```

## Local tests

```bash
python -m pip install -r requirements-launcher.txt pytest
python -m pytest
python scripts/audit_node_requirements.py
```

## Impact Pack frontend compatibility

Workflow setup and manual node repair apply a targeted compatibility fix to
the pinned Impact Pack script (upstream issue #1244). It preserves restored
switch inputs, captures the full stack for older frontend load paths, and uses
the node-object connection API. It does not change model downloads or Python
dependencies. Original JavaScript is retained as `impact-pack.js.dsnn-backup`,
which ComfyUI does not load as an extension.

To repair an already installed pack without reinstalling models, run the
standard-library-only `launcher/impact_compat.py` with the ComfyUI directory or
the Impact Pack repository directory as its argument. Then hard-refresh the
browser and reopen the original workflow JSON; a backend restart is not required.
Do not overwrite the original workflow with a partially loaded graph.

The isolated JavaScript regression harness accepts the repaired upstream script:
`node tests/impact_frontend_regression.cjs /path/to/impact-pack.js`. It exercises
repeated workflow restores, deep stacks, dynamic inputs, manual connections and
inverse-switch output preservation without a GPU.

## Publishing

The GitHub Actions workflow builds once and publishes the requested tag to
both registry mirrors:

```text
sdcioba/comfyui-workflow-launcher-vast
ghcr.io/simbo1005/comfyui-workflow-launcher-vast
```

Add a GitHub Actions secret named `DOCKERHUB_TOKEN`, then run **Build and
publish Vast.ai Docker image** with the desired tag. GHCR authentication uses
the workflow's built-in `GITHUB_TOKEN`; no additional GHCR secret is needed.
After the first publish, set the GHCR package visibility to **Public** in its
package settings. Select `publish_latest` only after the test image has been
promoted.

For a manual build:

```bash
docker build --platform linux/amd64 -t sdcioba/comfyui-workflow-launcher-vast:<tag> .
docker push sdcioba/comfyui-workflow-launcher-vast:<tag>
```

## November upstream preview

See [the integration notes](docs/upstream-2026-11-16.md) for the new tiles, isolated CUDA 13 runtime, preserved DSNN features and preview image tags.

## SNN KRAST resource refresh (17 November 2026)

SNN KRAST downloads REDQW21 Unlocked v2/v3, Vérité Realism, the Krea 2 LoRA with `sshs_legacy_hash=2534bbff`, and the Qwen Image 2.1 texture-fix VAE from `simbo926/dsnn-krea2-resources`, using the existing HF CLI transfer path. The Engineer BF16 text encoder also uses that HF mirror in both SNN KRAST and Krea 2 Extended. All additions are selected by default. REDQW v2 keeps its previous installed filename so existing workflows resolve it; v3 has its own filename. The separate companion KRQW2.1 LoRA still uses its existing Civitai source.

The pipeline includes `krea2RealVae_v10.safetensors` from its verified HF mirror, selected by default. It also installs `4xNomosWebPhoto_RealPLKSR.pth` from the [verified HF mirror](https://huggingface.co/panosgr/Upscaler/blob/da73b47506b4e795e3d440f5ddbcb405a8728552/4xNomosWebPhoto_RealPLKSR.pth), plus the pinned [DSNN-DeAI-Nodes stack](https://github.com/simbo1005/DSNN-DeAI-Nodes/tree/629260c26e2dc8e6d65844062bd8f729a0f78024). Vintage, Radiance, LC Lens and Bond are installed as ordinary sibling packages. The reviewed post-install step applies your exact Bond/camera overrides and GPU performance helper after protected dependency installation, without reinstalling Torch or SageAttention. ExifTool uses `libimage-exiftool-perl`. Existing workflow JSONs and generation settings are unchanged.

New instances obtain these source/catalog changes through automatic launcher updates. On an existing instance, update/restart the launcher, refresh the page and run SNN KRAST setup again; setup restarts ComfyUI to load the new nodes. No new base image is required for this change.

## China / restricted-network mirror mode

The **Use mirror** switch above the workflow tiles applies to workflow downloads, custom model links and custom node installation. It is off by default, is saved server-side in `/workspace/.dsnn/network.json`, and cannot change during an active installer/download queue. Turning it off restores the existing transfer path. SHA256/size checks, installed filenames, node commit pins and generation settings are unchanged.

- **Hugging Face:** defaults to [hf-mirror.com](https://hf-mirror.com/), using the same `hf download` CLI. Mirror mode sets `HF_ENDPOINT` and disables Xet CAS transfers so the client does not rely on blocked Xet hosts. Direct mode retains its existing Xet high-performance settings.
- **GitHub:** defaults to the [GH-Proxy service](https://gh-proxy.com/en/docs/quick-start), for clone/fetch, raw/release files, launcher bootstrap and the reviewed LC Vision wheel installer. Git rewrites live only in installer subprocess environments; origins, global Git configuration and pinned commits remain unchanged.
- **KRAST bundled nodes:** the tiny immutable Docker layer uses the service's public registry mirror, retaining its layer and per-file SHA256 verification.
- **Civitai:** the grabber first searches its catalog for a Hugging Face copy with exactly the same full SHA256 and size. Otherwise, configure a mirror map or a trusted Civitai endpoint. There is **no verified universal Civitai mirror supplied by default**. A file without a matching copy or configured endpoint is reported clearly; it is not silently downloaded from another model/version.

Template/environment options:

```text
DSNN_USE_MIRROR=1
DSNN_HF_MIRROR=https://hf-mirror.com
DSNN_GITHUB_MIRROR=https://gh-proxy.org
DSNN_REGISTRY_MIRROR=https://gh-proxy.org/v2/docker
```

`DSNN_USE_MIRROR=1` enables mirror mode before the first UI load, including GitHub bootstrap. The saved UI choice takes precedence on later starts. Use the newly baked mirror-capable image on a fresh China instance; an older image cannot fetch this update if its original GitHub bootstrap is blocked.

For a Civitai file that you have copied byte-for-byte to HF, put a JSON object in `/workspace/.dsnn/mirror-map.json` (or set `DSNN_MIRROR_MAP` to another local JSON path):

```json
{
  "FULL_ORIGINAL_SHA256": "https://huggingface.co/OWNER/REPO/resolve/COMMIT/FILENAME.safetensors"
}
```

Original Civitai catalog URLs can also be used as keys. Catalog downloads retain their original filename, expected size and SHA256 when using the alternative. To use an API-compatible Civitai proxy instead, set `DSNN_CIVITAI_MIRROR=https://YOUR_TRUSTED_HOST`; original `/api/download/models/...` paths and `fileId` parameters are appended.

By default the app does not send HF/Civitai access tokens to third-party mirrors, including tokens cached by the HF CLI. Public copies work without them. For private/gated downloads through a mirror you trust, explicitly set `DSNN_MIRROR_SEND_TOKENS=1`; that forwards the applicable HF/Civitai credentials to the selected mirror. GitHub bootstrap/proxy downloads are public-only and do not forward your GitHub token. Mirrors do not grant access to gated models.

The switch affects new download requests immediately. Restart ComfyUI to apply the HF endpoint to node-initiated automatic downloads; normal workflow setup already restarts it. Node code that hardcodes other download servers, PyPI/apt availability, GHCR image pulling before the app starts, and regional mirror reachability are separate dependencies. Local checks verify routing and small public files, not China bandwidth or GPU generation.

## Openjutsu-Genjutsu Testing

The new card installs the [OpenJutsu web app](https://github.com/D3voz/openjutsu/tree/7fe118bb5a61fcfac0148e1bfea3dd29884dbf26)
and ComfyUI API graphs. It uses the native SageAttention 2.2 image, pins a compatible
ComfyUI revision and restarts ComfyUI. Use a fresh instance to avoid interrupting jobs or
changing an existing ComfyUI checkout. Keep `LAUNCHER_AUTO_UPDATE=1` and
`LAUNCHER_GITHUB_REF=main`. Budget 81.1 GB for default weights or 95.7 GB with all
options, plus space for ComfyUI, dependencies, temporary files, source videos and outputs.

1. Add **`-p 3036:3036`** to the Vast template. For secure access use an HTTPS tunnel to port 3036 and set `OPENJUTSU_PUBLIC_URL` to the tunnel URL. The direct Vast port may be plain HTTP. Keep the local API proxy on 127.0.0.1:8189 private.
2. Set `HF_TOKEN` in the template after accepting [FLUX.3 Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy)
   access. For the optional [Ideogram 4.6 editor](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy)
   request access with the same account. Model licenses apply separately.
3. Leave `OPENJUTSU_PASSWORD` unset for one-click access. Click **Install selected**
   and then **OpenJutsu** in the same browser. Allow cookies on both sites. The browser
   sends a single-use ticket valid for 60 seconds. Opening port 3036 directly works
   after this handoff. No password file is created or read. Keep the launcher itself
   private, as the browser starting the installation is trusted. Use HTTPS on both ports.
4. To use different browsers, opt into password login by setting `OPENJUTSU_PASSWORD`
   to 12 or more characters in the template. The username in that mode is `openjutsu`.
   If you lose the installing browser's cookies, restart the launcher and run setup again.
   Go to **Object swap → From picture** and review the
   prepared image before rendering. In ComfyUI open the Openjutsu-Genjutsu Testing
   workflow folder, select an editable JSON graph and choose your own input media.
   The launcher uses the running server's node definitions to build 14 editable
   canvases, or 17 with Ideogram. API templates stay in the app's exports folder.
   Running setup again replaces unchanged legacy API copies in the sidebar and
   preserves edited files. Some utility graphs are individual stages of the web app.
5. The web services run with the launcher. After a container restart, select the
   same options and install again to verify existing files and restart the services.
   The compiled web app is reused for the same version.

FLUX.3, the original decoder and Metric3D Small are the defaults. The web app offers
these changes in **From picture** when the corresponding resources are selected.

- Ideogram 4.6 uses Magic Prompt, the original Qwen encoder for conditioning,
  reference latents and Snapback. FLUX.3 remains available.
- [Steppe](https://github.com/tensorforger/ComfyUI-Steppe) can translate the preview
  latent to AyVAE. It can change fine details. H3 can upscale 2×, raise 24 to 48 fps
  or combine both. Tiled decode still needs extra memory. Temporal output is roughly
  0.1 seconds shorter due to H3's frame grid.
- [FastForks 0.5](https://github.com/kleinicke/fastforks/tree/v0.5.0) is optional for
  Metric3D Large motion normals. Select it in the grabber, then choose it under
  **Motion guide**. It changes the guidance model. Check the original Metric3D
  weight terms before any commercial use. Speed depends on hardware and clip size.
- SolarRenderer offers an optional pair of Rank 64 LoRAs.
- H3 attention defaults to SageAttention 2.2. PyTorch SDPA is available for comparison.
  Sol-Attn and Spark-Attn are experimental sparse options. They can change results and
  fall back to dense attention for unsupported layers or short sequences.

## ComfyUI Manager in the CUDA 13 runtime

MiniMax H3 Motion Control, MiniMax H3 V2, DarkDesire H3 and Krea2 Pro
share ComfyUI Manager 4.6. Setup installs Manager in their own Python
environment and checks the Manager API before reporting that ComfyUI is ready.
Manager uses the existing ComfyUI port and the isolated runtime's custom nodes.

On an older installation, restart the launcher with automatic updates enabled.
Select the same tile and resources, then click **Install Selected** once.
Existing valid model files are reused. After setup, hard-refresh ComfyUI
and click **Extensions** in the sidebar to open **Nodes Manager**.

The grabber installs Viggle Remake directly from the pinned Hugging Face
source. Manager may omit it from the installed list or flag it as an invalid
installation because it has no Git or registry metadata. Keep that copy.
The grabber verifies all four Remake nodes in ComfyUI after startup.

## December pipeline additions

For the new 10sorlabs motion workflow, install **MiniMax H3 Motion Control**.
It uses the isolated CUDA 13 runtime and requires an NVIDIA 580+ driver and
a grabber image with the runtime bridge. Keep all nine model files selected
(about 68.1 GB). The launcher downloads them from Hugging Face, including a
hash-matched copy of REDGPT. It fetches only the two pinned Viggle source files
and verifies the four Remake nodes plus Video Helper Suite after restarting ComfyUI.
Load your motion workflow in that ComfyUI session. The upstream tile provides
resources, not a workflow JSON. The older WAN tiles remain available.

**MiniMax H3 V2** adds two LoRAs. **KRAST** includes the upstream advanced
sampler and uses the existing Hugging Face dataset for KRAST Raw. Keep using
**SNN KRAST** for the customized stack. **Krea 2 Community** installs the
[editable upstream workflow](https://github.com/10sorlabs/AI1-Model-Grabber/blob/de6f76a01546cd0ab77b8d4013ec1ee48719f2e9/workflows/10sorLabs_Krea2_Image_Community_Edition.json)
in ComfyUI's Workflows sidebar. User edits are preserved.
