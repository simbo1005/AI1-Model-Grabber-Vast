from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import sys
import time
from contextlib import asynccontextmanager, nullcontext
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from launcher import magi2, magi2_graphs, magi2_refmods, mirrors, openjutsu, prism, refmod_workflows, viggle, workflow_files
from launcher.runtime_profiles import MAGI_PROFILE, PROFILES, RuntimeController, PROFILE as ISOLATED_PROFILE
from launcher.civitai_download import download as download_civitai
from launcher.bundled_nodes import prepare_bundled_node
from launcher.krast_setup import ensure_placeholder
from launcher.warmup import run_warmup
from launcher.attention_setup import install_guard, install_relay_guard, verify_attention
from launcher.impact_compat import repair_impact_frontend
from launcher.node_setup import (
    ensure_system_tools,
    install_requirements as install_node_requirements,
    install_reviewed_post_install,
    node_registration_checks,
    prepare_repository,
    repair_seedvr_optional_imports,
)


SOURCE_ROOT = Path(
    os.getenv("LAUNCHER_SOURCE_ROOT", Path(__file__).resolve().parents[1])
).resolve()
STATIC_DIR = SOURCE_ROOT / "launcher" / "static"
CATALOG_PATH = Path(
    os.getenv("WORKFLOW_CATALOG", SOURCE_ROOT / "catalog" / "workflows.json")
).resolve()
COMFYUI_DIR = Path(
    os.getenv("COMFYUI_DIR", "/workspace/ComfyUI")
).resolve()
CUSTOM_NODES_DIR = COMFYUI_DIR / "custom_nodes"
COMFYUI_VENV = Path(
    os.getenv("COMFYUI_VENV", str(COMFYUI_DIR / ".venv-cu128"))
).resolve()
COMFYUI_LOCAL_URL = os.getenv("COMFYUI_LOCAL_URL", "http://127.0.0.1:8188").rstrip("/")
DEFAULT_HF_TOKEN_FILE = Path("/opt/dsnn/secrets/hf_token")
runtime_controller = RuntimeController(COMFYUI_DIR, COMFYUI_VENV, COMFYUI_LOCAL_URL)


def current_node_directory():
    return runtime_controller.nodes if runtime_controller.active() else CUSTOM_NODES_DIR


def current_comfy_python():
    return runtime_controller.python if runtime_controller.active() else COMFYUI_VENV / "bin" / "python"

# Current built-in model locations from ComfyUI's folder_paths.py, plus the two
# legacy physical directories that ComfyUI still searches for compatible files.
DEFAULT_MODEL_FOLDERS = (
    "checkpoints",
    "diffusion_models",
    "unet",
    "text_encoders",
    "clip",
    "clip_vision",
    "loras",
    "vae",
    "vae_approx",
    "controlnet",
    "upscale_models",
    "latent_upscale_models",
    "embeddings",
    "style_models",
    "model_patches",
    "audio_encoders",
    "background_removal",
    "frame_interpolation",
    "geometry_estimation",
    "optical_flow",
    "detection",
    "classifiers",
    "photomaker",
    "gligen",
    "hypernetworks",
    "diffusers",
    "configs",
    "datasets",
)


class InstallCancelled(Exception):
    pass


class ProcessTimedOut(RuntimeError):
    """A bounded installer subprocess did not finish in time."""


class NetworkSettingsRequest(BaseModel):
    use_mirror: bool


class WorkflowInstallRequest(BaseModel):
    selected_resources: list[str] | None = None


COMFYUI_UPSTREAM = "https://github.com/Comfy-Org/ComfyUI.git"
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
_NETWORK_FAILURE_MARKERS = (
    "read timed out",
    "timed out",
    "could not resolve",
    "temporary failure",
    "temporarily limiting",
    "http 429",
    "connection",
    "name resolution",
    "network is unreachable",
    "max retries exceeded",
)
_MISSING_BUILD_BACKEND_MARKERS = (
    "no module named",
    "modulenotfounderror",
    "cmake must be installed",
    "cmake is not installed",
)


@dataclass
class JobState:
    status: str = "idle"
    workflow_id: str | None = None
    title: str | None = None
    stage: str = "idle"
    message: str = "Choose a workflow to begin."
    current_file: str | None = None
    file_index: int = 0
    file_count: int = 0
    downloaded_bytes: int = 0
    total_bytes: int = 0
    file_downloaded_bytes: int = 0
    file_total_bytes: int = 0
    bytes_per_second: float = 0
    percent: float = 0
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    node_checks: list[dict[str, Any]] = field(default_factory=list)
    comfy_url: str = ""
    jupyter_url: str = ""
    restart_required: bool = False
    comfy_restarted: bool = False
    warmup_status: str = "not-requested"
    runtime_profile: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def export(self) -> dict[str, Any]:
        result = asdict(self)
        result["percent"] = round(max(0, min(100, self.percent)), 1)
        result["bytes_per_second"] = round(max(0, self.bytes_per_second), 1)
        return result


class CustomModelRequest(BaseModel):
    url: str
    location: str


class CustomNodeRequest(BaseModel):
    url: str


@dataclass
class CustomModelState:
    id: str
    url: str = field(repr=False)
    source_host: str = ""
    location: str = ""
    filename: str = "Resolving filename..."
    status: str = "queued"
    message: str = "Waiting in download queue."
    downloaded_bytes: int = 0
    total_bytes: int = 0
    bytes_per_second: float = 0
    percent: float = 0
    error: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    started_at: str | None = None
    completed_at: str | None = None
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def export(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_host": self.source_host,
            "location": self.location,
            "filename": self.filename,
            "status": self.status,
            "message": self.message,
            "downloaded_bytes": self.downloaded_bytes,
            "total_bytes": self.total_bytes,
            "bytes_per_second": round(max(0, self.bytes_per_second), 1),
            "percent": round(max(0, min(100, self.percent)), 1),
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "updated_at": self.updated_at,
        }


@dataclass
class CustomNodeState:
    id: str
    url: str = field(repr=False)
    source_host: str = "github.com"
    name: str = "Resolving repository..."
    status: str = "queued"
    message: str = "Waiting in install queue."
    percent: float = 0
    error: str | None = None
    restart_required: bool = False
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    started_at: str | None = None
    completed_at: str | None = None
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def export(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_host": self.source_host,
            "name": self.name,
            "status": self.status,
            "message": self.message,
            "percent": round(max(0, min(100, self.percent)), 1),
            "error": self.error,
            "restart_required": self.restart_required,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "updated_at": self.updated_at,
        }


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def validate_custom_model_url(raw_url: str) -> str:
    url = raw_url.strip()
    if not url or len(url) > 8192:
        raise RuntimeError("Enter a valid model download URL.")
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise RuntimeError("Model links must use http:// or https://.")
    return url


def validate_model_location(raw_location: str) -> tuple[str, Path]:
    location = raw_location.strip().replace("\\", "/").strip("/")
    if not location or len(location) > 180:
        raise RuntimeError("Choose a valid model location.")

    relative = PurePosixPath(location)
    if any(part in {"", ".", ".."} for part in relative.parts):
        raise RuntimeError("The custom model location is not safe.")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._ -]*", part) for part in relative.parts):
        raise RuntimeError(
            "Folder names may contain letters, numbers, spaces, dots, dashes and underscores."
        )

    models_dir = (COMFYUI_DIR / "models").resolve()
    destination = (models_dir / Path(*relative.parts)).resolve()
    if not destination.is_relative_to(models_dir):
        raise RuntimeError("The model location must stay inside ComfyUI/models.")
    return relative.as_posix(), destination


def available_model_locations() -> list[str]:
    locations = list(DEFAULT_MODEL_FOLDERS)
    models_dir = COMFYUI_DIR / "models"
    if models_dir.is_dir():
        for root, directories, _files in os.walk(models_dir, followlinks=False):
            directories[:] = [name for name in directories if not name.startswith(".")]
            root_path = Path(root)
            for name in directories:
                path = root_path / name
                try:
                    relative = path.relative_to(models_dir).as_posix()
                    validate_model_location(relative)
                except (ValueError, RuntimeError):
                    continue
                if relative not in locations:
                    locations.append(relative)
    return locations


def safe_download_filename(raw_name: str) -> str:
    name = unquote(raw_name).replace("\\", "/").rsplit("/", 1)[-1].strip()
    name = name.strip('"\'')
    if not name or name in {".", ".."} or "\x00" in name:
        return "model-download"
    if len(name) > 240:
        suffix = Path(name).suffix[:20]
        name = f"{Path(name).stem[: 240 - len(suffix)]}{suffix}"
    return name


def filename_from_url(url: str) -> str:
    parts = urlsplit(url)
    candidate = Path(parts.path).name
    if not candidate:
        candidate = f"model-{uuid4().hex[:8]}"
    return safe_download_filename(candidate)


def filename_from_response(response: httpx.Response, fallback: str) -> str:
    disposition = response.headers.get("content-disposition", "")
    extended = re.search(r"filename\*\s*=\s*UTF-8''([^;]+)", disposition, re.IGNORECASE)
    regular = re.search(r'filename\s*=\s*"?([^";]+)', disposition, re.IGNORECASE)
    if extended:
        return safe_download_filename(extended.group(1))
    if regular:
        return safe_download_filename(regular.group(1))

    redirected = filename_from_url(str(response.url))
    generic = {"download", "models", "resolve", "main", "model-download"}
    if redirected.lower() not in generic:
        return redirected
    return safe_download_filename(fallback)


def custom_download_request(url: str) -> tuple[str, dict[str, str]]:
    url = mirrors.custom_source(url, load_catalog())
    parts = urlsplit(url)
    hostname = (parts.hostname or "").lower()
    headers = {"User-Agent": "dsnn-Model-Grabber/1.1"}

    if hostname == "huggingface.co" or hostname.endswith(".huggingface.co"):
        token = huggingface_token()
        if token and (not mirrors.enabled() or mirrors.flag("DSNN_MIRROR_SEND_TOKENS")):
            headers["Authorization"] = f"Bearer {token}"
    elif hostname == "civitai.com" or hostname.endswith(".civitai.com"):
        token = (os.getenv("CIVITAI_TOKEN") or os.getenv("CIVITAI_API_TOKEN") or "").strip()
        query = dict(parse_qsl(parts.query, keep_blank_values=True))
        if token and "token" not in query and (not mirrors.enabled() or mirrors.flag("DSNN_MIRROR_SEND_TOKENS")):
            query["token"] = token
            url = urlunsplit(
                (parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment)
            )

    return mirrors.request(url, headers)


def response_sha256(response: httpx.Response) -> str:
    for header in ("x-linked-etag", "x-checksum-sha256", "x-amz-checksum-sha256"):
        value = response.headers.get(header, "").strip().strip('"')
        if re.fullmatch(r"[a-fA-F0-9]{64}", value):
            return value.lower()
    return ""


def validate_custom_node_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip("/")
    if not url or len(url) > 2048:
        raise RuntimeError("Enter a valid GitHub repository link.")
    parts = urlsplit(url)
    path_parts = [part for part in parts.path.split("/") if part]
    if (
        parts.scheme != "https"
        or (parts.hostname or "").lower() != "github.com"
        or len(path_parts) != 2
    ):
        raise RuntimeError("Custom nodes must use a GitHub repository link.")
    owner, repository = path_parts
    repository = repository.removesuffix(".git")
    safe_part = r"[A-Za-z0-9][A-Za-z0-9._-]*"
    if not re.fullmatch(safe_part, owner) or not re.fullmatch(safe_part, repository):
        raise RuntimeError("The GitHub repository link is not valid.")
    return f"https://github.com/{owner}/{repository}.git"


def custom_node_name(url: str) -> str:
    name = Path(urlsplit(url).path.rstrip("/")).name.removesuffix(".git")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise RuntimeError("The custom node repository name is not safe.")
    return name


def normalized_git_remote(url: str) -> str:
    normalized = url.strip().rstrip("/").removesuffix(".git")
    if normalized.startswith("https://github.com/"):
        return normalized.lower()
    return normalized


def link_or_copy(source: Path, target: Path) -> bool:
    """Hard-link a model into a node checkout, falling back to a safe copy."""
    try:
        target.unlink(missing_ok=True)
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
        return True
    except Exception:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def load_catalog() -> dict[str, Any]:
    try:
        data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RuntimeError(f"Workflow catalog not found: {CATALOG_PATH}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Workflow catalog is invalid JSON: {exc}") from exc

    workflows = data.get("workflows")
    if not isinstance(workflows, list):
        raise RuntimeError("Workflow catalog must contain a 'workflows' list.")

    seen: set[str] = set()
    for workflow in workflows:
        if not isinstance(workflow, dict):
            raise RuntimeError(f"Workflow entry is not an object: {workflow!r}")
        workflow_id = workflow.get("id")
        if not isinstance(workflow_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", workflow_id):
            raise RuntimeError(f"Invalid workflow id: {workflow_id!r}")
        if workflow_id in seen:
            raise RuntimeError(f"Duplicate workflow id: {workflow_id}")
        seen.add(workflow_id)

        profile = workflow.get("runtime_profile")
        if (workflow_id == magi2.ID) != (profile == MAGI_PROFILE):
            raise RuntimeError("The MAGI-2 profile belongs only to its own tile.")
        if profile not in {None, "", *PROFILES}:
            raise RuntimeError(f"Unsupported runtime profile: {profile}")

        links = workflow.get("model_links", [])
        if not isinstance(links, list):
            raise RuntimeError(f"Workflow {workflow_id} model_links must be a list.")
        for link in links:
            if not isinstance(link, dict):
                raise RuntimeError(f"Workflow {workflow_id} has an invalid model link.")
            source = str(link.get("source", ""))
            destination = str(link.get("destination", ""))
            source_path = PurePosixPath(source)
            destination_path = PurePosixPath(destination)
            if (
                not source
                or source_path.is_absolute()
                or ".." in source_path.parts
                or "\\" in source
                or not source_path.parts
                or source_path.parts[0] != "models"
            ):
                raise RuntimeError(f"Workflow {workflow_id} has an unsafe model link source.")
            if (
                not destination
                or destination_path.is_absolute()
                or ".." in destination_path.parts
                or "\\" in destination
                or not destination_path.parts
                or destination_path.parts[0] != "custom_nodes"
            ):
                raise RuntimeError(
                    f"Workflow {workflow_id} has an unsafe model link destination."
                )
            if source_path.name != destination_path.name:
                raise RuntimeError(f"Workflow {workflow_id} has a renaming model link.")
    return data


def public_catalog() -> dict[str, Any]:
    catalog = load_catalog()
    allowed = {
        "id",
        "title",
        "description",
        "badge",
        "accent",
        "thumbnail",
        "estimated_size",
        "disabled",
    }
    category_labels = {
        "diffusion_models": "Diffusion models",
        "checkpoints": "Checkpoints",
        "loras": "LoRAs",
        "upscale_models": "Upscale models",
        "vae": "VAEs",
        "text_encoders": "Text encoders",
        "clip_vision": "CLIP vision",
        "controlnet": "ControlNet models",
        "sams": "SAM models",
        "annotators": "Preprocessor models",
        "ultralytics": "Detection models",
        "detection": "Detection models",
        "frame_interpolation": "Frame interpolation",
    }

    def public_resource(file_spec: dict[str, Any]) -> dict[str, Any]:
        destination = str(file_spec.get("destination", ""))
        parts = PurePosixPath(destination).parts
        category = parts[1] if len(parts) > 2 and parts[0] == "models" else "other"
        return {
            "id": destination,
            "name": str(file_spec.get("name") or PurePosixPath(destination).name),
            "category": category,
            "category_label": category_labels.get(category, "Supporting resources"),
            **({"option": file_spec["option"], "category": file_spec["option"],
                "category_label": (openjutsu.OPTIONS | prism.OPTIONS)[file_spec["option"]]} if file_spec.get("option") else {}),
            "size_bytes": max(0, int(file_spec.get("size_bytes", 0))),
            "selected_by_default": file_spec.get("default_selected", True) is not False,
        }

    workflows = []
    for workflow in catalog["workflows"]:
        public_workflow = {key: value for key, value in workflow.items() if key in allowed}
        if workflow["id"] in refmod_workflows.H3:
            public_workflow["description"] += " Includes RefMod Studio for photos, video and audio."
        public_workflow["resources"] = magi2.resources(workflow) if workflow["id"] == magi2.ID else [
            public_resource(file_spec) for file_spec in workflow.get("files", [])
        ]
        selected_bytes = sum(item["size_bytes"] for item in public_workflow["resources"] if item["selected_by_default"])
        baseline = 57_000_000
        public_workflow["download_estimates"] = {
            "total_bytes": selected_bytes, "baseline_bytes_per_second": baseline,
            "default_minutes": max(1, (selected_bytes + baseline*60 - 1)//(baseline*60)) if selected_bytes else 0,
            "transfer_only": True,
        }
        if workflow["id"] == magi2.ID:
            public_workflow["runtime_note"] = "Driver 580+ · separate CUDA 13 · 380 GB disk recommended"
        elif workflow.get("runtime_profile") == ISOLATED_PROFILE:
            public_workflow["runtime_note"] = "NVIDIA 580+ · isolated CUDA 13 runtime"
        workflows.append(public_workflow)

    return {
        "version": catalog.get("version", 1),
        "workflows": workflows,
    }


def workflow_with_selected_resources(
    workflow: dict[str, Any], selected_resources: list[str] | None
) -> dict[str, Any]:
    """Return an install plan containing only the resources selected in the UI."""
    files = workflow.get("files", [])
    if workflow.get("id") == magi2.ID:
        return magi2.plan(workflow, selected_resources)
    available = {str(item.get("destination", "")): item for item in files}
    if selected_resources is None:
        selected = {
            destination
            for destination, item in available.items()
            if item.get("default_selected", True) is not False
        }
    else:
        selected = set(selected_resources)
        unknown = sorted(selected - available.keys())
        if unknown:
            raise HTTPException(status_code=400, detail="Unknown workflow resource selected.")

    for option in {spec["option"] for spec in files if spec.get("option")}:
        group = {path for path, spec in available.items() if spec.get("option") == option}
        if group & selected and not group <= selected:
            raise HTTPException(status_code=400, detail=f"Select the complete {option} option.")
    plan = dict(workflow)
    plan["files"] = [
        item for item in files if str(item.get("destination", "")) in selected
    ]
    plan["model_links"] = [
        link
        for link in workflow.get("model_links", [])
        if str(link.get("source", "")) in selected
    ]
    return plan


def vast_public_url(internal_port: int) -> str:
    public_host = os.getenv("PUBLIC_IPADDR", "").strip()
    public_port = os.getenv(f"VAST_TCP_PORT_{internal_port}", "").strip()
    if not public_host or not public_port.isdigit():
        return ""
    if ":" in public_host and not public_host.startswith("["):
        public_host = f"[{public_host}]"
    configured_scheme = os.getenv("VAST_PUBLIC_SCHEME", "").strip().lower()
    https_enabled = os.getenv("ENABLE_HTTPS", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    scheme = configured_scheme if configured_scheme in {"http", "https"} else (
        "https" if https_enabled else "http"
    )
    return f"{scheme}://{public_host}:{public_port}"


def openjutsu_public_url() -> str:
    explicit = os.getenv("OPENJUTSU_PUBLIC_URL", "").strip()
    if explicit.startswith(("https://", "http://")):
        return explicit.rstrip("/")
    return vast_public_url(3036)


def comfy_public_url() -> str:
    explicit = os.getenv("COMFYUI_PUBLIC_URL", "").strip()
    if explicit:
        return explicit.rstrip("/")
    return vast_public_url(8188)


def jupyter_public_url() -> str:
    explicit = os.getenv("JUPYTER_PUBLIC_URL", "").strip()
    if explicit:
        return explicit.rstrip("/")
    return vast_public_url(8080)


def safe_destination(relative_path: str) -> Path:
    if not relative_path or Path(relative_path).is_absolute():
        raise RuntimeError("A download destination must be relative to the ComfyUI directory.")
    destination = (COMFYUI_DIR / relative_path).resolve()
    if not destination.is_relative_to(COMFYUI_DIR):
        raise RuntimeError(f"Unsafe download destination: {relative_path}")
    return destination


def huggingface_token() -> str:
    token = (
        os.getenv("HF_TOKEN", "").strip()
        or os.getenv("HUGGING_FACE_HUB_TOKEN", "").strip()
    )
    if token:
        return token

    token_file = Path(
        os.getenv("HF_TOKEN_FILE", str(DEFAULT_HF_TOKEN_FILE))
    ).expanduser()
    try:
        return token_file.read_text(encoding="utf-8").strip()
    except (FileNotFoundError, OSError):
        return ""


def hf_download_environment(*, requires_token: bool) -> dict[str, str]:
    """Build a fast Xet environment without exposing credentials in argv."""
    environment = os.environ.copy()
    token = huggingface_token()
    if requires_token and not token:
        raise RuntimeError("This file requires Hugging Face access.")
    if token:
        environment["HF_TOKEN"] = token

    # Do not depend on the container image inheriting these values. The launcher
    # can update independently of the image, and Vast templates may override its
    # environment. Hugging Face documents 16 range requests as the default and
    # recommends increasing it when network bandwidth remains available.
    environment["HF_XET_HIGH_PERFORMANCE"] = "1"
    environment.pop("HF_HUB_DISABLE_XET", None)
    environment.setdefault(
        "HF_XET_NUM_CONCURRENT_RANGE_GETS",
        os.getenv("LAUNCHER_HF_XET_RANGE_GETS", "32"),
    )
    return mirrors.hf_environment(environment, requires_token=requires_token)


def tokenized_request(file_spec: dict[str, Any]) -> tuple[str, dict[str, str]]:
    file_spec = mirrors.file_spec(file_spec, load_catalog())
    url = str(file_spec.get("url", "")).strip()
    if not url.startswith(("https://", "http://")):
        raise RuntimeError(f"Invalid URL for {file_spec.get('name', 'download')}")

    auth = file_spec.get("auth", "none")
    headers = {"User-Agent": "dsnn-Model-Grabber/1.0"}

    if auth == "huggingface":
        token = huggingface_token()
        if not token:
            raise RuntimeError(
                f"{file_spec.get('name', 'This file')} requires Hugging Face access."
            )
        headers["Authorization"] = f"Bearer {token}"
    elif auth == "civitai":
        token = os.getenv("CIVITAI_TOKEN") or os.getenv("CIVITAI_API_TOKEN")
        if not token:
            raise RuntimeError(
                f"{file_spec.get('name', 'This file')} requires CIVITAI_TOKEN."
            )
        parts = urlsplit(url)
        query = dict(parse_qsl(parts.query, keep_blank_values=True))
        query["token"] = token
        url = urlunsplit(
            (parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment)
        )
    elif auth == "github":
        token = os.getenv("GITHUB_TOKEN")
        if not token:
            raise RuntimeError(
                f"{file_spec.get('name', 'This file')} requires GITHUB_TOKEN."
            )
        headers["Authorization"] = f"Bearer {token}"
        headers["Accept"] = "application/octet-stream"
    elif auth not in {"none", None, ""}:
        raise RuntimeError(f"Unknown authentication type: {auth}")

    return mirrors.request(url, headers)


def wget_command(
    url: str,
    headers: dict[str, str],
    *,
    destination_dir: Path,
    resume: bool,
    output_file: Path | None = None,
) -> list[str]:
    """Build the native downloader command used for large workflow assets."""
    command = [
        "wget",
        "--no-verbose",
        "--show-progress",
        "--progress=dot:giga",
        "--tries=4",
        "--waitretry=2",
        "--timeout=30",
        "--max-redirect=10",
        "--no-hsts",
        "--no-cookies",
    ]
    for name, value in headers.items():
        command.append(f"--header={name}: {value}")
    if resume:
        command.extend(["--continue", f"--directory-prefix={destination_dir}"])
    if output_file is not None:
        command.extend(["--output-document", str(output_file)])
    command.append(url)
    return command


def hf_download_command(
    reference: tuple[str, str, str, str], *, destination_dir: Path
) -> list[str]:
    """Build the official Hub CLI command without exposing a token in argv."""
    repo_id, repo_type, revision, filename = reference
    return [
        "hf",
        "download",
        repo_id,
        filename,
        "--repo-type",
        repo_type,
        "--revision",
        revision,
        "--local-dir",
        str(destination_dir),
    ]


def huggingface_file_reference(url: str) -> tuple[str, str, str, str] | None:
    """Return (repo_id, repo_type, revision, filename) for a Hub /resolve/ URL."""
    url = mirrors.canonical_hf_url(url)
    parts = urlsplit(url)
    hostname = (parts.hostname or "").lower()
    if hostname != "huggingface.co" and not hostname.endswith(".huggingface.co"):
        return None
    segments = [unquote(part) for part in parts.path.split("/") if part]
    try:
        resolve_index = segments.index("resolve")
    except ValueError:
        return None
    if resolve_index < 2 or len(segments) <= resolve_index + 2:
        return None
    repo_type = "model"
    repo_segments = segments[:resolve_index]
    if repo_segments[0] in {"datasets", "spaces"}:
        repo_type = repo_segments[0][:-1]
        repo_segments = repo_segments[1:]
    if len(repo_segments) != 2:
        return None
    return (
        "/".join(repo_segments),
        repo_type,
        segments[resolve_index + 1],
        "/".join(segments[resolve_index + 2 :]),
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def xet_incomplete_bytes(staging_dir: Path, started_at_ns: int) -> int:
    """Return physically written Xet bytes, accounting for sparse preallocation."""
    download_cache = staging_dir / ".cache" / "huggingface" / "download"
    try:
        written: list[int] = []
        for candidate in download_cache.rglob("*.incomplete"):
            stat = candidate.stat()
            if stat.st_mtime_ns < started_at_ns:
                continue
            block_count = getattr(stat, "st_blocks", None)
            if block_count is None:
                written.append(stat.st_size)
            else:
                written.append(min(stat.st_size, max(0, block_count * 512)))
        return max(written, default=0)
    except OSError:
        return 0


def rolling_transfer_rate(
    samples: deque[tuple[float, int]],
    sampled_at: float,
    current_bytes: int,
    *,
    window_seconds: float = 5.0,
) -> tuple[int, float]:
    """Smooth chunked Xet progress over a short rolling time window."""
    previous_bytes = samples[-1][1] if samples else 0
    observed_bytes = max(previous_bytes, max(0, current_bytes))
    samples.append((sampled_at, observed_bytes))
    cutoff = sampled_at - max(0.5, window_seconds)
    while len(samples) > 2 and samples[1][0] <= cutoff:
        samples.popleft()
    elapsed = sampled_at - samples[0][0]
    transferred = observed_bytes - samples[0][1]
    speed = transferred / elapsed if elapsed > 0 and transferred > 0 else 0.0
    return observed_bytes, speed


def needs_build_isolation(output: str) -> bool:
    """Only retry without isolation when the failure names a missing backend."""
    lowered = output.lower()
    return not any(marker in lowered for marker in _NETWORK_FAILURE_MARKERS) and any(
        marker in lowered for marker in _MISSING_BUILD_BACKEND_MARKERS
    )


def process_timeout(command: tuple[str | Path, ...]) -> float:
    """Bound network and package-manager operations without penalising normal work."""
    values = tuple(str(part) for part in command)
    if "pip" in values or any(Path(value).name == "install.py" for value in values[1:]):
        return 1800
    if values and values[0] == "git":
        return 60 if any(part in {"remote", "cat-file", "rev-parse"} for part in values) else 600
    return 600


def safe_diagnostic_text(value: str) -> str:
    """Keep diagnostics useful without retaining URLs, paths, or credentials."""
    value = re.sub(r"https?://\S+", "[url]", value)
    value = re.sub(r"(?<!\w)/\S+", "[path]", value)
    return value[:180]


def human_seconds(seconds: float) -> str:
    seconds = max(0, round(seconds))
    minutes, remainder = divmod(seconds, 60)
    return f"{minutes}m {remainder}s" if minutes else f"{remainder}s"


class CustomModelController:
    def __init__(self) -> None:
        self.items: dict[str, CustomModelState] = {}
        self.pending: deque[str] = deque()
        self.worker_task: asyncio.Task[None] | None = None
        self.lock = asyncio.Lock()

    def snapshot(self) -> dict[str, Any]:
        active_statuses = {"queued", "downloading", "error"}
        queue = [
            item.export()
            for item in self.items.values()
            if item.status in active_statuses
        ]
        downloaded = [
            item.export()
            for item in reversed(self.items.values())
            if item.status in {"complete", "skipped"}
        ]
        return {
            "locations": available_model_locations(),
            "queue": queue,
            "downloaded": downloaded,
        }

    async def enqueue(self, raw_url: str, raw_location: str) -> dict[str, Any]:
        url = validate_custom_model_url(raw_url)
        location, _destination = validate_model_location(raw_location)
        item = CustomModelState(
            id=uuid4().hex,
            url=url,
            source_host=(urlsplit(url).hostname or "download").lower(),
            location=location,
            filename=filename_from_url(url),
        )

        async with self.lock:
            self.items[item.id] = item
            self.pending.append(item.id)
            if not self.worker_task or self.worker_task.done():
                self.worker_task = asyncio.create_task(self._drain_queue())
        return item.export()

    async def _drain_queue(self) -> None:
        while True:
            async with self.lock:
                if not self.pending:
                    self.worker_task = None
                    return
                item_id = self.pending.popleft()
            item = self.items[item_id]
            await self._run_item(item)

    def update(self, item: CustomModelState, **changes: Any) -> None:
        for key, value in changes.items():
            setattr(item, key, value)
        item.updated_at = utc_now()

    async def _run_item(self, item: CustomModelState) -> None:
        partial: Path | None = None
        try:
            if not COMFYUI_DIR.exists():
                raise RuntimeError("ComfyUI is not ready yet.")

            location, folder = validate_model_location(item.location)
            folder.mkdir(parents=True, exist_ok=True)
            self.update(
                item,
                status="downloading",
                message="Connecting to the model host...",
                started_at=utc_now(),
                error=None,
            )

            url, headers = custom_download_request(item.url)
            timeout = httpx.Timeout(connect=30, read=None, write=30, pool=30)
            async with httpx.AsyncClient(follow_redirects=True, timeout=timeout) as client:
                async with client.stream("GET", url, headers=headers) as response:
                    if response.status_code in {401, 403}:
                        raise RuntimeError("Access denied by the model host.")
                    if response.is_error:
                        raise RuntimeError(
                            f"Download failed (HTTP {response.status_code})."
                        )

                    content_type = response.headers.get("content-type", "").lower()
                    if "text/html" in content_type:
                        raise RuntimeError(
                            "The link returned a web page instead of a model file."
                        )

                    filename = filename_from_response(response, item.filename)
                    destination = (folder / filename).resolve()
                    if not destination.is_relative_to(folder.resolve()):
                        raise RuntimeError("The download filename is not safe.")

                    partial = destination.with_name(f"{destination.name}.part")
                    partial.unlink(missing_ok=True)

                    total = int(response.headers.get("content-length", "0") or 0)
                    linked_size = int(response.headers.get("x-linked-size", "0") or 0)
                    if linked_size > 0:
                        total = linked_size
                    remote_sha = response_sha256(response)

                    self.update(
                        item,
                        location=location,
                        filename=filename,
                        total_bytes=total,
                        message=f"Checking {filename}...",
                    )

                    if destination.is_file() and destination.stat().st_size > 0:
                        same_size = total > 0 and destination.stat().st_size == total
                        same_hash = False
                        if same_size and remote_sha:
                            same_hash = (
                                await asyncio.to_thread(file_sha256, destination)
                                == remote_sha
                            )
                        if same_size and (same_hash or not remote_sha):
                            self.update(
                                item,
                                status="skipped",
                                message="Model already found — download skipped.",
                                downloaded_bytes=destination.stat().st_size,
                                total_bytes=destination.stat().st_size,
                                bytes_per_second=0,
                                percent=100,
                                completed_at=utc_now(),
                            )
                            return

                    started = time.monotonic()
                    downloaded = 0
                    self.update(item, message=f"Downloading {filename}...")
                    with partial.open("wb") as handle:
                        async for chunk in response.aiter_bytes(1024 * 1024):
                            handle.write(chunk)
                            downloaded += len(chunk)
                            elapsed = max(time.monotonic() - started, 0.01)
                            percent = (downloaded / total * 100) if total else 0
                            self.update(
                                item,
                                downloaded_bytes=downloaded,
                                bytes_per_second=downloaded / elapsed,
                                percent=percent,
                            )

            if not partial or not partial.exists():
                raise RuntimeError("The model host returned no file data.")
            if item.total_bytes and partial.stat().st_size != item.total_bytes:
                raise RuntimeError("The downloaded file has an unexpected size.")

            if remote_sha:
                self.update(item, message=f"Verifying {item.filename}...", bytes_per_second=0)
                actual_sha = await asyncio.to_thread(file_sha256, partial)
                if actual_sha != remote_sha:
                    raise RuntimeError("The downloaded file failed checksum verification.")

            os.replace(partial, destination)
            self.update(
                item,
                status="complete",
                message="Download complete.",
                downloaded_bytes=destination.stat().st_size,
                total_bytes=destination.stat().st_size,
                bytes_per_second=0,
                percent=100,
                completed_at=utc_now(),
            )
        except httpx.RequestError as exc:
            if partial:
                partial.unlink(missing_ok=True)
            self.update(
                item,
                status="error",
                message="Download failed.",
                error=f"Network error ({type(exc).__name__}).",
                bytes_per_second=0,
                completed_at=utc_now(),
            )
        except Exception as exc:
            if partial:
                partial.unlink(missing_ok=True)
            self.update(
                item,
                status="error",
                message="Download failed.",
                error=str(exc),
                bytes_per_second=0,
                completed_at=utc_now(),
            )


class CustomNodeController:
    def __init__(self) -> None:
        self.items: dict[str, CustomNodeState] = {}
        self.pending: deque[str] = deque()
        self.worker_task: asyncio.Task[None] | None = None
        self.lock = asyncio.Lock()

    def snapshot(self) -> dict[str, Any]:
        active_statuses = {"queued", "cloning", "installing", "error"}
        return {
            "queue": [
                item.export()
                for item in self.items.values()
                if item.status in active_statuses
            ],
            "downloaded": [
                item.export()
                for item in reversed(self.items.values())
                if item.status in {"complete", "skipped"}
            ],
        }

    async def enqueue(self, raw_url: str) -> dict[str, Any]:
        url = validate_custom_node_url(raw_url)
        item = CustomNodeState(
            id=uuid4().hex,
            url=url,
            source_host=(urlsplit(url).hostname or "github.com").lower(),
            name=custom_node_name(url),
        )
        async with self.lock:
            self.items[item.id] = item
            self.pending.append(item.id)
            if not self.worker_task or self.worker_task.done():
                self.worker_task = asyncio.create_task(self._drain_queue())
        return item.export()

    async def _drain_queue(self) -> None:
        while True:
            async with self.lock:
                if not self.pending:
                    self.worker_task = None
                    return
                item_id = self.pending.popleft()
            await self._run_item(self.items[item_id])

    def update(self, item: CustomNodeState, **changes: Any) -> None:
        for key, value in changes.items():
            setattr(item, key, value)
        item.updated_at = utc_now()

    async def _run_process(self, *command: str | Path) -> tuple[int, str]:
        """Bound custom-node commands so a stalled network operation cannot hang forever."""
        process = await asyncio.create_subprocess_exec(
            *(str(part) for part in command),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=mirrors.process_environment(runtime_controller.environment() if runtime_controller.active() else None),
        )
        try:
            output, _ = await asyncio.wait_for(process.communicate(), process_timeout(command))
        except asyncio.TimeoutError:
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), timeout=5)
                except asyncio.TimeoutError:
                    process.kill()
                    await process.wait()
            raise ProcessTimedOut(f"Command timed out after {human_seconds(process_timeout(command))}.")
        return process.returncode or 0, output.decode(errors="replace")

    async def _origin_url(self, destination: Path) -> str:
        returncode, output = await self._run_process(
            "git",
            "-C",
            str(destination),
            "remote",
            "get-url",
            "origin",
        )
        if returncode:
            return ""
        return output.strip()

    async def _repair_requirements(self, root: Path, item: CustomNodeState) -> None:
        if normalized_git_remote(item.url) == (
            "https://github.com/numz/comfyui-seedvr2_videoupscaler"
        ):
            repair_seedvr_optional_imports(root)
        elif normalized_git_remote(item.url) == (
            "https://github.com/ltdrdata/comfyui-impact-pack"
        ):
            repair_impact_frontend(root)
        requirements = root / "requirements.txt"
        if not requirements.is_file():
            return
        self.update(item, status="installing", message="Checking Python requirements…", percent=82)
        python = current_comfy_python()
        if not python.exists():
            raise RuntimeError(f"ComfyUI's Python environment is not ready: {COMFYUI_VENV}")
        with (runtime_controller.requirements(requirements) if runtime_controller.active() else nullcontext(requirements)) as reviewed_requirements:
            code, output = await install_node_requirements(
                reviewed_requirements, python, self._run_process, needs_build_isolation,
            )
        if code:
            raise RuntimeError("Custom node requirements failed: " + output[-1500:])

    async def _run_item(self, item: CustomNodeState) -> None:
        staging: Path | None = None
        try:
            if not COMFYUI_DIR.exists():
                raise RuntimeError("ComfyUI is not ready yet.")

            current_node_directory().mkdir(parents=True, exist_ok=True)
            destination = (current_node_directory() / item.name).resolve()
            if not destination.is_relative_to(current_node_directory().resolve()):
                raise RuntimeError("The custom node destination is not safe.")

            self.update(
                item,
                status="cloning",
                message=f"Checking {item.name}...",
                percent=5,
                started_at=utc_now(),
                error=None,
            )

            if destination.exists():
                existing_origin = await self._origin_url(destination)
                if existing_origin and normalized_git_remote(existing_origin) == normalized_git_remote(item.url):
                    if not (destination / "__init__.py").is_file():
                        raise RuntimeError("The existing node package is incomplete (missing __init__.py).")
                    await self._repair_requirements(destination, item)
                    self.update(
                        item,
                        status="complete",
                        message="Existing node checked and requirements repaired. Restart ComfyUI to load it.",
                        percent=100,
                        restart_required=True,
                        completed_at=utc_now(),
                    )
                    return
                raise RuntimeError(
                    f"A folder named {item.name} already exists but does not match this repository."
                )

            staging = (current_node_directory() / f".dsnn-{item.id}.part").resolve()
            if not staging.is_relative_to(current_node_directory().resolve()):
                raise RuntimeError("The temporary custom node path is not safe.")
            shutil.rmtree(staging, ignore_errors=True)

            self.update(
                item,
                message=f"Cloning {item.name}...",
                percent=12,
            )
            returncode, output = await self._run_process(
                "git",
                "clone",
                "--filter=blob:none",
                "--single-branch",
                "--depth=1",
                item.url,
                str(staging),
            )
            if returncode:
                raise RuntimeError(
                    "Git could not clone this custom node: "
                    f"{output[-500:]}"
                )

            self.update(item, percent=74, message="Repository cloned.")
            if not (staging / "__init__.py").is_file():
                raise RuntimeError("The cloned node package has no __init__.py.")
            await self._repair_requirements(staging, item)

            os.replace(staging, destination)
            staging = None
            self.update(
                item,
                status="complete",
                message="Custom node installed. Restart ComfyUI to load it.",
                percent=100,
                restart_required=True,
                completed_at=utc_now(),
            )
        except Exception as exc:
            if staging:
                shutil.rmtree(staging, ignore_errors=True)
            self.update(
                item,
                status="error",
                message="Custom node installation failed.",
                error=str(exc),
                percent=0,
                completed_at=utc_now(),
            )


@dataclass
class ComfyServiceState:
    status: str = "idle"
    message: str = "ComfyUI is running."
    error: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def export(self) -> dict[str, Any]:
        return asdict(self)


def comfy_ready(response: httpx.Response, path: str = "/system_stats") -> bool:
    """A provider's HTTP 200 loading page cannot accept a workflow."""
    if response.status_code != 200:
        return False
    try:
        body = response.json()
    except ValueError:
        return False
    if not isinstance(body, dict):
        return False
    if path == "/dsnn/runtime":
        return body.get("supports_isolation") is True
    return isinstance(body.get("system"), dict) and isinstance(body.get("devices"), list)


class ComfyServiceController:
    def __init__(self) -> None:
        self.state = ComfyServiceState()
        self.task: asyncio.Task[None] | None = None
        self.lock = asyncio.Lock()

    def update(self, **changes: Any) -> None:
        for key, value in changes.items():
            setattr(self.state, key, value)
        self.state.updated_at = utc_now()

    async def start(self) -> dict[str, Any]:
        async with self.lock:
            if self.task and not self.task.done():
                return self.state.export()
            self.state = ComfyServiceState(
                status="restarting",
                message="Restarting ComfyUI…",
                started_at=utc_now(),
            )
            self.task = asyncio.create_task(self._restart())
            return self.state.export()

    async def wait(self) -> dict[str, Any]:
        task = self.task
        if task:
            await task
        if self.state.status == "error":
            raise RuntimeError(self.state.error or "ComfyUI restart failed.")
        return self.state.export()

    async def _is_ready(self, client: httpx.AsyncClient) -> bool:
        try:
            response = await client.get(f"{COMFYUI_LOCAL_URL}/system_stats")
            return comfy_ready(response)
        except httpx.RequestError:
            return False

    async def _restart(self) -> None:
        if runtime_controller.active():
            try:
                await runtime_controller.restart()
                mark_comfy_restart_complete()
                self.update(status="ready", message="Isolated ComfyUI restarted and is ready.", error=None, completed_at=utc_now())
            except Exception as exc:
                self.update(status="error", message="ComfyUI restart failed.", error=str(exc), completed_at=utc_now())
            return
        timeout = httpx.Timeout(connect=3, read=5, write=5, pool=3)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                manager = await client.get(f"{COMFYUI_LOCAL_URL}/manager/version")
                if manager.status_code != 200:
                    raise RuntimeError(
                        "ComfyUI Manager is unavailable, so ComfyUI could not be restarted."
                    )

                try:
                    response = await client.post(
                        f"{COMFYUI_LOCAL_URL}/manager/reboot",
                        json={},
                    )
                    if response.status_code >= 400:
                        raise RuntimeError(
                            f"ComfyUI Manager rejected the restart (HTTP {response.status_code})."
                        )
                except httpx.RequestError:
                    # A successful reboot normally closes the current HTTP connection.
                    pass

                started = time.monotonic()
                saw_offline = False
                while time.monotonic() - started < int(os.getenv("COMFYUI_RESTART_TIMEOUT", "300")):
                    await asyncio.sleep(1)
                    ready = await self._is_ready(client)
                    saw_offline = saw_offline or not ready
                    if ready and (saw_offline or time.monotonic() - started >= 4):
                        mark_comfy_restart_complete()
                        self.update(
                            status="ready",
                            message="ComfyUI restarted and is ready.",
                            error=None,
                            completed_at=utc_now(),
                        )
                        return
            raise RuntimeError("ComfyUI did not become ready again within the restart timeout.")
        except Exception as exc:
            self.update(
                status="error",
                message="ComfyUI restart failed.",
                error=str(exc),
                completed_at=utc_now(),
            )


class JobController:
    def __init__(self) -> None:
        self.state = JobState(
            comfy_url=comfy_public_url(),
            jupyter_url=jupyter_public_url(),
        )
        self.task: asyncio.Task[None] | None = None
        self.cancel_event = asyncio.Event()
        self.lock = asyncio.Lock()
        self.diagnostics: deque[dict[str, Any]] = deque(maxlen=100)
        self.node_failures: dict[str, str] = {}
        self.isolated = False

    @property
    def node_directory(self):
        return runtime_controller.nodes if self.isolated else CUSTOM_NODES_DIR

    @property
    def node_python(self):
        return runtime_controller.python if self.isolated else COMFYUI_VENV / "bin" / "python"

    @property
    def node_run(self):
        return runtime_controller.isolated_run(self._run_process) if self.isolated else self._run_process

    def update(self, **changes: Any) -> None:
        for key, value in changes.items():
            setattr(self.state, key, value)
        self.state.updated_at = utc_now()

    def add_warning(self, warning: str) -> None:
        self.state.warnings.append(warning)
        self.state.updated_at = utc_now()

    async def start(self, workflow: dict[str, Any]) -> dict[str, Any]:
        async with self.lock:
            if self.task and not self.task.done():
                raise HTTPException(status_code=409, detail="A workflow is already installing.")
            if any(task and not task.done() for task in (custom_node_controller.worker_task, comfy_service_controller.task)):
                raise HTTPException(status_code=409, detail="Wait for custom-node installation or ComfyUI restart to finish before choosing a workflow.")
            if workflow.get("disabled"):
                raise HTTPException(status_code=400, detail="This workflow is not available yet.")

            self.cancel_event = asyncio.Event()
            self.node_failures.clear()
            self.state = JobState(
                status="running",
                workflow_id=workflow["id"],
                title=workflow.get("title", workflow["id"]),
                stage="preparing",
                message="Preparing workflow…",
                comfy_url=comfy_public_url(),
                jupyter_url=jupyter_public_url(),
                started_at=utc_now(),
            )
            self.task = asyncio.create_task(self._run(workflow))
            return self.state.export()

    async def cancel(self) -> dict[str, Any]:
        if self.task and not self.task.done():
            self.cancel_event.set()
            self.update(message="Cancelling…")
        return self.state.export()

    def check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise InstallCancelled()

    def record_diagnostic(
        self, phase: str, label: str, started: float, *, result: str = "ok"
    ) -> None:
        self.diagnostics.append(
            {
                "phase": phase,
                "label": safe_diagnostic_text(label),
                "seconds": round(max(0, time.monotonic() - started), 2),
                "result": result,
                "at": utc_now(),
            }
        )

    async def _stop_process(self, process: asyncio.subprocess.Process) -> None:
        if process.returncode is not None:
            return
        process.terminate()
        try:
            await asyncio.wait_for(process.wait(), timeout=5)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()

    async def _run(self, workflow: dict[str, Any]) -> None:
        try:
            is_demo = bool(workflow.get("demo"))
            if is_demo:
                await self._run_demo(workflow)
            else:
                await self._install_workflow(workflow)
            if not is_demo:
                self.state.restart_required = True
                self.update(
                    stage="restarting",
                    message="Restarting ComfyUI to load the installed workflow…",
                    current_file=None,
                    percent=99,
                    bytes_per_second=0,
                )
                try:
                    if self.isolated:
                        await runtime_controller.activate()
                    else:
                        await comfy_service_controller.start()
                        await comfy_service_controller.wait()
                    self.state.restart_required = False
                    self.state.comfy_restarted = True
                except Exception as exc:
                    if workflow.get("custom_nodes"):
                        raise RuntimeError(
                            f"ComfyUI restart failed; custom nodes could not be verified: {exc}"
                        ) from exc
                    self.add_warning(f"Automatic ComfyUI restart: {exc}")
                checks = list(workflow.get("custom_nodes", []))
                if workflow["id"] == openjutsu.ID and "fastforks" in openjutsu.selected(workflow):
                    checks.append({"name": "FastForks", "required_node_types": ["DSNNFastForksNormals"]})
                if workflow.get("required_core_node_types"):
                    checks.append({"name": "ComfyUI core",
                                   "required_node_types": workflow["required_core_node_types"],
                                   "required_input_options": workflow_files.required_options(workflow)})
                registry = await self._verify_custom_nodes(checks)
                if workflow["id"] in refmod_workflows.H3:
                    self.update(stage="installing", message="Installing MiniMax H3 RefMod Studio workflows…")
                    user = (runtime_controller.folder if self.isolated else COMFYUI_DIR) / "user"
                    missing = await asyncio.to_thread(
                        refmod_workflows.install_h3, workflow["id"], user, COMFYUI_DIR, registry,
                    )
                    if missing:
                        self.add_warning("Some H3 RefMod workflows need additional models. Select " + ", ".join(missing))
                if workflow["id"] == magi2.ID:
                    self.update(stage="installing", message="Adding editable MAGI-2 Studio workflows…")
                    fallback = runtime_controller.report["versions"].get("magi_attention") == "PyTorch"
                    attention = "pytorch" if fallback else "auto"
                    references = workflow.get("references", True)
                    await asyncio.to_thread(magi2_graphs.install, runtime_controller.folder / "user", references, attention)
                    if references:
                        await asyncio.to_thread(magi2_refmods.install, runtime_controller, attention)
                        await asyncio.to_thread(
                            refmod_workflows.install_motion, runtime_controller.folder / "user", registry, attention,
                        )
                if workflow["id"] == prism.ID:
                    self.update(stage="installing", message="Installing SNN Prism workflows in ComfyUI…")
                    await asyncio.to_thread(
                        prism.publish_graphs, runtime_controller.folder / "user", self.node_directory,
                    )
                if workflow.get("require_sage_attention"):
                    await verify_attention(COMFYUI_LOCAL_URL)
                if workflow["id"] == openjutsu.ID:
                    self.update(stage="installing", message="Writing editable OpenJutsu workflows for ComfyUI…")
                    await asyncio.to_thread(
                        openjutsu.install_graphs, openjutsu.installation(COMFYUI_DIR),
                        COMFYUI_DIR, openjutsu.selected(workflow), registry,
                    )
                    self.update(stage="starting", message="Checking OpenJutsu and the local proxy…")
                    await openjutsu.services.start(
                        COMFYUI_DIR, COMFYUI_LOCAL_URL, workflow, self.check_cancelled
                    )
                if workflow.get("warmup_profile"):
                    if os.getenv("LAUNCHER_WARMUP", "1").lower() in {"0", "false", "off"}:
                        self.state.warmup_status = "disabled"
                    elif self.state.warnings:
                        self.state.warmup_status = "deferred"
                        self.add_warning("Warmup deferred until missing resources have been installed.")
                    else:
                        self.state.warmup_status = "running"
                        try:
                            self.state.warmup_status = await run_warmup(
                                COMFYUI_LOCAL_URL, COMFYUI_DIR, workflow, self.check_cancelled,
                                lambda message: self.update(stage="warming", message=message, bytes_per_second=0),
                                self.add_warning,
                            )
                        except InstallCancelled:
                            self.state.warmup_status = "cancelled"
                            raise
                        except Exception as exc:
                            self.state.warmup_status = "failed"
                            self.add_warning("Automatic warmup: "+str(exc))

            warning_count = len(self.state.warnings)
            login = openjutsu.services.login if workflow.get("id") == openjutsu.ID and not is_demo else ""
            if workflow["id"] == magi2.ID:
                login = "Ready. Open ComfyUI → Workflows → MAGI-2 Studio."
                if workflow.get("references", True):
                    login += " Open RefMods to save or reuse a character."
                if warning_count:
                    login += " Review setup warnings below."
            self.update(
                status="complete",
                stage="complete",
                message=login or (
                    f"Setup finished with {warning_count} skipped "
                    f"{'item' if warning_count == 1 else 'items'}. Review the warning"
                    f"{'' if warning_count == 1 else 's'} below."
                    if warning_count
                    else (
                        "Workflow ready. ComfyUI restarted automatically."
                        if self.state.comfy_restarted
                        else "Workflow ready."
                    )
                ),
                current_file=None,
                file_downloaded_bytes=self.state.file_total_bytes,
                percent=100,
                bytes_per_second=0,
                completed_at=utc_now(),
            )
        except InstallCancelled:
            self.update(
                status="cancelled",
                stage="cancelled",
                message="Installation cancelled. Partial downloads can resume later.",
                bytes_per_second=0,
                completed_at=utc_now(),
            )
        except Exception as exc:
            self.update(
                status="error",
                stage="error",
                message="The workflow could not be installed.",
                error=str(exc),
                bytes_per_second=0,
                completed_at=utc_now(),
            )
        finally:
            runtime_controller.release()

    async def _run_demo(self, workflow: dict[str, Any]) -> None:
        duration = float(
            os.getenv(
                "DEMO_DURATION_OVERRIDE",
                workflow.get("demo_seconds", 6),
            )
        )
        duration = max(0.1, duration)
        total = int(workflow.get("demo_bytes", 64 * 1024 * 1024))
        steps = max(10, int(duration * 10))
        started = time.monotonic()
        self.update(
            stage="downloading",
            message="Testing the download engine…",
            current_file="placeholder-model.safetensors",
            file_index=1,
            file_count=1,
            total_bytes=total,
            file_total_bytes=total,
        )
        for step in range(steps + 1):
            self.check_cancelled()
            fraction = step / steps
            downloaded = int(total * fraction)
            elapsed = max(time.monotonic() - started, 0.01)
            self.update(
                downloaded_bytes=downloaded,
                file_downloaded_bytes=downloaded,
                bytes_per_second=downloaded / elapsed,
                percent=fraction * 100,
            )
            await asyncio.sleep(duration / steps)

    async def _wait_for_comfyui(self, path="/system_stats") -> None:
        timeout = int(os.getenv("COMFYUI_READY_TIMEOUT", "600"))
        started = time.monotonic()
        python = COMFYUI_VENV / "bin" / "python"
        async with httpx.AsyncClient(timeout=5) as client:
            while True:
                self.check_cancelled()
                if COMFYUI_DIR.is_dir() and python.is_file():
                    try:
                        response = await client.get(f"{COMFYUI_LOCAL_URL}{path}")
                        if comfy_ready(response, path):
                            return
                    except httpx.HTTPError:
                        pass
                if time.monotonic() - started > timeout:
                    raise RuntimeError(
                        "ComfyUI and its configured Python environment did not become ready. "
                        f"Check COMFYUI_DIR and COMFYUI_VENV ({COMFYUI_VENV})."
                    )
                self.update(stage="preparing", message="Waiting for ComfyUI and its Python environment…")
                await asyncio.sleep(1)

    async def _update_comfyui(self, ref: str = "") -> None:
        if ref and not _COMMIT_SHA.fullmatch(ref):
            raise RuntimeError("ComfyUI must use a pinned commit SHA.")
        git_directory = COMFYUI_DIR / ".git"
        requirements = COMFYUI_DIR / "requirements.txt"
        if not git_directory.is_dir():
            raise RuntimeError(
                "ComfyUI cannot be updated because its Git repository was not found."
            )

        self.check_cancelled()
        _returncode, head_before = await self._run_process(
            "git", "-C", COMFYUI_DIR, "rev-parse", "HEAD"
        )
        head_before = head_before.strip().lower()
        if ref:
            upstream_head = ref
        else:
            _returncode, upstream_head = await self._run_process(
                "git", "ls-remote", COMFYUI_UPSTREAM, "refs/heads/master"
            )
            upstream_head = upstream_head.split("\t", 1)[0].strip().lower()
        if _COMMIT_SHA.fullmatch(head_before) and head_before == upstream_head:
            self.update(
                stage="updating",
                message="ComfyUI is already current — update skipped.",
                bytes_per_second=0,
            )
            return

        commands: list[tuple[str, tuple[str | Path, ...]]] = [
            (
                "Configuring the official ComfyUI repository…",
                (
                    "git",
                    "-C",
                    COMFYUI_DIR,
                    "remote",
                    "set-url",
                    "origin",
                    COMFYUI_UPSTREAM,
                ),
            ),
            (
                "Downloading the latest ComfyUI version…",
                ("git", "-C", COMFYUI_DIR, "fetch", "--prune", "origin", ref or "master"),
            ),
            (
                "Installing the latest ComfyUI version…",
                ("git", "-C", COMFYUI_DIR, "reset", "--hard", ref or "origin/master"),
            ),
        ]
        for message, command in commands:
            self.check_cancelled()
            self.update(stage="updating", message=message, bytes_per_second=0)
            returncode, output = await self._run_process(*command)
            if returncode:
                raise RuntimeError(f"ComfyUI update failed: {output[-500:]}")

        _returncode, head_after = await self._run_process(
            "git", "-C", COMFYUI_DIR, "rev-parse", "HEAD"
        )
        if _COMMIT_SHA.fullmatch(head_before) and head_after.strip().lower() == head_before:
            self.update(
                stage="updating",
                message="ComfyUI did not change — requirements install skipped.",
                bytes_per_second=0,
            )
            return

        if not requirements.is_file():
            raise RuntimeError("ComfyUI requirements.txt was not found after the update.")

        python = COMFYUI_VENV / "bin" / "python"
        if not python.exists():
            python = Path(sys.executable)
        self.update(
            stage="updating",
            message="Installing the latest ComfyUI requirements…",
            bytes_per_second=0,
        )
        returncode, output = await install_node_requirements(
            requirements, python, self._run_process, lambda output: False,
        )
        if returncode:
            raise RuntimeError(f"ComfyUI requirements failed: {output[-500:]}")

    async def _install_workflow(self, workflow: dict[str, Any]) -> None:
        if workflow.get("require_sage_attention") and not Path("/opt/dsnn-attention/build.json").is_file():
            raise RuntimeError("This workflow requires the new SageAttention image (Vast 1.4-test / RunPod 2.4-test). Updating launcher files alone cannot add compiled CUDA kernels.")
        if workflow.get("id") == openjutsu.ID:
            root = openjutsu.installation(COMFYUI_DIR)
            root.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            openjutsu.template_password()
            if not huggingface_token() and any(
                f.get("auth") == "huggingface" and not safe_destination(f["destination"]).is_file()
                for f in workflow.get("files", [])
            ):
                raise RuntimeError("Set HF_TOKEN with FLUX.3 access in the template. "
                                   "Ideogram also needs access when selected.")
        profile = workflow.get("runtime_profile")
        self.isolated = profile in PROFILES
        if self.isolated:
            if not runtime_controller.feature.is_file():
                raise RuntimeError("This workflow requires the isolated-runtime image: Vast 1.5-test / RunPod 2.5-test.")
            await self._wait_for_comfyui("/dsnn/runtime")
            if profile == MAGI_PROFILE:
                self.update(stage="runtime", message="Checking MAGI-2 disk space and sequential read speed…")
                rate = await asyncio.to_thread(
                    magi2.preflight, workflow, safe_destination, COMFYUI_DIR.parent / ".dsnn-runtimes" / MAGI_PROFILE
                )
                if rate is not None and rate < 3500:
                    self.add_warning(f"Disk read estimate {rate} MB/s. MAGI-2 may run slowly on this disk.")
            await runtime_controller.select_profile(profile)
            await runtime_controller.prepare(
                self._run_process,
                lambda message: self.update(stage="runtime", message=message, bytes_per_second=0),
                self.check_cancelled,
                require_ngx=any(n.get("name")=="ComfyUI_Nvidia_VFX_Nodes" for n in workflow.get("custom_nodes",[])),
            )
            self.update(runtime_profile=profile)
            if profile == MAGI_PROFILE:
                runtime_controller.report["versions"]["disk_read_MB_s"] = rate
        else:
            await runtime_controller.deactivate()
            await self._wait_for_comfyui()
        if workflow.get("require_sage_attention"):
            install_guard(CUSTOM_NODES_DIR)
        files = workflow.get("files", [])
        nodes = workflow.get("custom_nodes", [])
        model_links = workflow.get("model_links", [])
        should_update_comfyui = bool(workflow.get("update_comfyui"))
        if not files and not nodes and not should_update_comfyui:
            raise RuntimeError(
                "This workflow does not define any files, custom nodes or updates."
            )

        if should_update_comfyui and not self.isolated:
            if workflow.get("comfyui_ref"):
                await self._update_comfyui(workflow["comfyui_ref"])
            else:
                await self._update_comfyui()

        await self._ensure_system_packages(workflow.get("system_packages", []))
        if profile == MAGI_PROFILE:
            # Surface environment errors before committing to a 304 GB transfer.
            await self._install_custom_nodes(nodes, before_transfer=True)
            if self.node_failures:
                raise RuntimeError("MAGI-2 node setup failed before downloading models. Check setup warnings.")
            if workflow.get("references", True):
                await asyncio.to_thread(magi2_refmods.examples, self.node_directory)
            await magi2.check_runtime(self, runtime_controller)
            for spec in workflow.get("reuse", []):
                if spec.get("sha256"):
                    self.check_cancelled()
                    self.update(stage="verifying", message=f"Checking existing {spec['name']}…")
                    if await asyncio.to_thread(file_sha256, safe_destination(spec["destination"])) != spec["sha256"]:
                        raise RuntimeError(f"Existing {spec['name']} failed verification. Select its bundle to repair it.")

        known_total = sum(
            max(0, int(file_spec.get("size_bytes", 0))) for file_spec in files
        )
        completed_bytes = 0
        failed_files = []
        download_ceiling = 88 if nodes else 99
        self.update(
            stage="downloading",
            message="Downloading workflow files…",
            file_count=len(files),
            total_bytes=known_total,
        )

        timeout = httpx.Timeout(connect=30, read=None, write=30, pool=30)
        async with httpx.AsyncClient(follow_redirects=True, timeout=timeout) as client:
            for index, file_spec in enumerate(files):
                self.check_cancelled()
                name = str(
                    file_spec.get("name")
                    or Path(str(file_spec.get("destination", "file"))).name
                )
                started = time.monotonic()
                try:
                    downloaded = await self._download_file(
                        client,
                        file_spec,
                        index,
                        len(files),
                        completed_bytes,
                        known_total,
                        download_ceiling,
                    )
                    completed_bytes += downloaded
                    self.record_diagnostic("download", name, started)
                except InstallCancelled:
                    self.record_diagnostic("download", name, started, result="cancelled")
                    raise
                except Exception as exc:
                    self.record_diagnostic("download", name, started, result="failed")
                    failed_files.append(Path(file_spec["destination"]).name)
                    self.add_warning(f"{name}: {exc}")
                    self.update(
                        message=f"{name} failed — skipped; continuing setup…",
                        percent=((index + 1) / max(len(files), 1)) * download_ceiling,
                        bytes_per_second=0,
                    )

        if failed_files and workflow.get("id") in {magi2.ID, prism.ID, "h3-motion-control", "krea-2-community", "krast"}:
            raise RuntimeError("Selected models failed to download. See Skipped items, then retry: "
                               + ", ".join(failed_files))

        if workflow.get("hf_cache_snapshots"):
            selected = {file["destination"] for file in files}
            for snapshot in workflow["hf_cache_snapshots"]:
                needed = {snapshot["directory"]+"/"+name for name in snapshot["files"]}
                if not needed.issubset(selected):
                    self.add_warning("Depth preprocessor cache was not seeded: its complete resource set was not selected.")
                    continue
                code, output = await self._run_process(
                    COMFYUI_VENV / "bin" / "python", Path(__file__).with_name("hf_cache.py"),
                    COMFYUI_DIR, json.dumps([snapshot]),
                )
                if code:
                    raise RuntimeError("Depth preprocessor cache could not be prepared: "+output[-1000:])

        if nodes and profile != MAGI_PROFILE:
            await self._install_custom_nodes(nodes)
        if any(node.get("name") == "ComfyUI_LC_MaskMaker_nodes" for node in nodes):
            self.update(stage="installing", message="Checking RelayVSR window attention…")
            script = install_relay_guard(self.node_directory)
            code, output = await self.node_run(self.node_python, script)
            if code:
                raise RuntimeError("RelayVSR compatibility check failed: " + output[-1000:])
        if model_links:
            self.update(stage="installing", message="Placing custom-node model files…")
            await self._apply_model_links(model_links)
        if workflow.get("id") == openjutsu.ID:
            await openjutsu.prepare(self, workflow, COMFYUI_DIR)
        if workflow.get("id") == "krea-2-community":
            workflow_files.install_community(COMFYUI_DIR)
        if workflow.get("prepare_krast_placeholder"):
            self.update(stage="installing", message="Preparing the reference-image input…")
            await ensure_placeholder(COMFYUI_LOCAL_URL)

    async def _download_file(
        self,
        client: httpx.AsyncClient,
        file_spec: dict[str, Any],
        index: int,
        file_count: int,
        completed_bytes: int,
        known_total: int,
        download_ceiling: float,
    ) -> int:
        name = str(file_spec.get("name") or Path(file_spec["destination"]).name)
        destination = safe_destination(str(file_spec["destination"]))
        destination.parent.mkdir(parents=True, exist_ok=True)
        expected_size = max(0, int(file_spec.get("size_bytes", 0)))
        expected_sha = str(file_spec.get("sha256", "")).lower().strip()

        # Clear the previous model's counters before any slow work (including an
        # existing-file checksum) so the panel never pairs an old numerator with
        # this file's size.
        self.update(
            stage="downloading",
            message=f"Preparing {name}…",
            current_file=name,
            file_index=index + 1,
            file_downloaded_bytes=0,
            file_total_bytes=expected_size,
            downloaded_bytes=completed_bytes,
            total_bytes=known_total,
            bytes_per_second=0,
            percent=(index / max(file_count, 1)) * download_ceiling,
        )

        if destination.exists() and destination.stat().st_size > 0:
            size_matches = not expected_size or destination.stat().st_size == expected_size
            hash_matches = (
                not expected_sha
                or await asyncio.to_thread(file_sha256, destination) == expected_sha
            )
            if size_matches and hash_matches:
                completed = destination.stat().st_size
                fraction = (index + 1) / max(file_count, 1)
                self.update(
                    current_file=name,
                    file_index=index + 1,
                    file_downloaded_bytes=completed,
                    file_total_bytes=completed,
                    downloaded_bytes=completed_bytes + completed,
                    percent=fraction * download_ceiling,
                    message=f"{name} already exists — skipped.",
                )
                return completed

        url, headers = tokenized_request(file_spec)
        partial = destination.with_name(destination.name + ".part")
        hf_reference = huggingface_file_reference(url)
        if hf_reference:
            return await self._download_file_with_hf_cli(
                hf_reference,
                name,
                destination,
                partial,
                expected_size,
                expected_sha,
                index,
                file_count,
                completed_bytes,
                known_total,
                download_ceiling,
                requires_token=file_spec.get("auth") == "huggingface",
            )
        if file_spec.get("auth") == "civitai" and shutil.which("aria2c"):
            return await self._download_file_with_aria2(
                url, headers, name, destination, partial, expected_size, expected_sha,
                index, file_count, completed_bytes, known_total, download_ceiling,
            )
        if shutil.which("wget"):
            return await self._download_file_with_wget(
                url,
                headers,
                name,
                destination,
                partial,
                expected_size,
                expected_sha,
                index,
                file_count,
                completed_bytes,
                known_total,
                download_ceiling,
            )

        partial_size = partial.stat().st_size if partial.exists() else 0
        if partial_size:
            headers["Range"] = f"bytes={partial_size}-"

        self.update(
            stage="downloading",
            message=f"Downloading {name}…",
            current_file=name,
            file_index=index + 1,
            file_downloaded_bytes=partial_size,
            file_total_bytes=expected_size,
        )

        started = time.monotonic()
        request_started_at = partial_size
        try:
            async with client.stream("GET", url, headers=headers) as response:
                if response.status_code in {401, 403}:
                    raise RuntimeError(
                        f"Access denied while downloading {name}. Check the required token."
                    )
                if response.is_error:
                    raise RuntimeError(
                        f"Download failed for {name} (HTTP {response.status_code})."
                    )

                resumed = response.status_code == 206 and partial_size > 0
                mode = "ab" if resumed else "wb"
                if not resumed:
                    partial_size = 0
                    request_started_at = 0

                response_length = int(response.headers.get("content-length", "0") or 0)
                file_total = expected_size or (partial_size + response_length)
                current = partial_size

                with partial.open(mode) as handle:
                    async for chunk in response.aiter_bytes(1024 * 1024):
                        self.check_cancelled()
                        handle.write(chunk)
                        current += len(chunk)
                        elapsed = max(time.monotonic() - started, 0.01)
                        speed = (current - request_started_at) / elapsed
                        file_fraction = current / file_total if file_total else 0
                        overall_fraction = (
                            (index + file_fraction) / max(file_count, 1)
                        )
                        aggregate = completed_bytes + current
                        self.update(
                            file_downloaded_bytes=current,
                            file_total_bytes=file_total,
                            downloaded_bytes=aggregate,
                            total_bytes=known_total or file_total,
                            bytes_per_second=speed,
                            percent=overall_fraction * download_ceiling,
                        )
        except httpx.RequestError as exc:
            raise RuntimeError(
                f"Network error while downloading {name} ({type(exc).__name__})."
            ) from None

        if expected_size and partial.stat().st_size != expected_size:
            raise RuntimeError(
                f"{name} has the wrong size after download; it was left as a .part file."
            )
        if expected_sha:
            self.update(message=f"Verifying {name}…", bytes_per_second=0)
            actual_sha = await asyncio.to_thread(file_sha256, partial)
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"Checksum verification failed for {name}; the .part file was retained."
                )

        os.replace(partial, destination)
        return destination.stat().st_size

    async def _download_file_with_hf_cli(
        self,
        reference: tuple[str, str, str, str],
        name: str,
        destination: Path,
        partial: Path,
        expected_size: int,
        expected_sha: str,
        index: int,
        file_count: int,
        completed_bytes: int,
        known_total: int,
        download_ceiling: float,
        *,
        requires_token: bool,
    ) -> int:
        """Use Hugging Face's CLI, which invokes hf_xet at high performance."""
        _repo_id, _repo_type, _revision, filename = reference
        staging_dir = destination.parent / ".dsnn-hf-downloads"
        staging_dir.mkdir(parents=True, exist_ok=True)
        if not shutil.which("hf"):
            raise RuntimeError("The Hugging Face 'hf' CLI is missing from this image.")
        try:
            environment = hf_download_environment(requires_token=requires_token)
        except RuntimeError:
            raise RuntimeError(f"{name} requires Hugging Face access.") from None
        started = time.monotonic()
        started_at_ns = time.time_ns()
        self.update(
            stage="downloading",
            message=f"Downloading {name} with Hugging Face CLI…",
            current_file=name,
            file_index=index + 1,
            file_downloaded_bytes=0,
            file_total_bytes=expected_size,
            bytes_per_second=0,
        )
        process = await asyncio.create_subprocess_exec(
            *hf_download_command(reference, destination_dir=staging_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=environment,
        )
        download_task = asyncio.create_task(process.communicate())
        speed_samples: deque[tuple[float, int]] = deque([(started, 0)])
        try:
            while not download_task.done():
                await asyncio.sleep(0.4)
                self.check_cancelled()
                measured = await asyncio.to_thread(
                    xet_incomplete_bytes, staging_dir, started_at_ns
                )
                sampled_at = time.monotonic()
                current, speed = rolling_transfer_rate(
                    speed_samples, sampled_at, measured
                )
                file_total = expected_size or current
                fraction = min(current / file_total, 0.999) if file_total else 0
                self.update(
                    file_downloaded_bytes=current,
                    file_total_bytes=file_total,
                    downloaded_bytes=completed_bytes + current,
                    total_bytes=known_total or file_total,
                    bytes_per_second=speed,
                    percent=((index + fraction) / max(file_count, 1)) * download_ceiling,
                )
        except InstallCancelled:
            await self._stop_process(process)
            await download_task
            raise
        _stdout, stderr = await download_task
        if process.returncode:
            detail = stderr.decode(errors="replace").strip().splitlines()
            raise RuntimeError(
                f"Hugging Face CLI failed while downloading {name}: "
                f"{detail[-1] if detail else 'unknown error'}"
            )
        downloaded_path = (staging_dir / filename).resolve()
        if not downloaded_path.is_relative_to(staging_dir.resolve()):
            raise RuntimeError(f"Hugging Face returned an unsafe path for {name}.")
        if not downloaded_path.is_file():
            raise RuntimeError(f"Hugging Face did not create a download for {name}.")

        os.replace(downloaded_path, partial)
        current = partial.stat().st_size
        if expected_size and current != expected_size:
            raise RuntimeError(
                f"{name} has the wrong size after download; it was left as a .part file."
            )
        self.update(
            file_downloaded_bytes=current,
            file_total_bytes=expected_size or current,
            downloaded_bytes=completed_bytes + current,
            total_bytes=known_total or current,
            percent=((index + 1) / max(file_count, 1)) * download_ceiling,
        )
        if expected_sha:
            self.update(message=f"Verifying {name}…", bytes_per_second=0)
            actual_sha = await asyncio.to_thread(file_sha256, partial)
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"Checksum verification failed for {name}; the .part file was retained."
                )
        os.replace(partial, destination)
        return destination.stat().st_size

    async def _download_file_with_aria2(
        self, url, headers, name, destination, partial, expected_size, expected_sha,
        index, file_count, completed_bytes, known_total, download_ceiling,
    ) -> int:
        staging_dir = destination.parent / ".dsnn-downloads"
        staging_dir.mkdir(parents=True, exist_ok=True)
        staging_file = staging_dir / (destination.name + ".part")
        if partial.exists() and not staging_file.exists():
            os.replace(partial, staging_file)

        def progress(current, total, speed, connections):
            file_total = expected_size or total
            fraction = min(current / file_total, .999) if file_total else 0
            self.update(
                stage="downloading", message=f"Downloading {name} from Civitai ({connections} connections)…",
                current_file=name, file_index=index+1,
                file_downloaded_bytes=current, file_total_bytes=file_total,
                downloaded_bytes=completed_bytes+current, total_bytes=known_total or file_total,
                bytes_per_second=speed,
                percent=((index+fraction)/max(file_count,1))*download_ceiling,
            )

        progress(0, expected_size, 0, 0)
        await download_civitai(url, headers, staging_file, progress, self.check_cancelled)
        size = staging_file.stat().st_size
        if expected_size and size != expected_size:
            raise RuntimeError(f"{name} has the wrong size after download; partial data was retained.")
        os.replace(staging_file, partial)
        self.update(message=f"Verifying {name}…", bytes_per_second=0,
                    file_downloaded_bytes=size, file_total_bytes=expected_size or size)
        if expected_sha and await asyncio.to_thread(file_sha256, partial) != expected_sha:
            raise RuntimeError(f"Checksum verification failed for {name}; the .part file was retained.")
        os.replace(partial, destination)
        self.update(downloaded_bytes=completed_bytes+size,
                    percent=((index+1)/max(file_count,1))*download_ceiling)
        return size

    async def _download_file_with_wget(
        self,
        url: str,
        headers: dict[str, str],
        name: str,
        destination: Path,
        partial: Path,
        expected_size: int,
        expected_sha: str,
        index: int,
        file_count: int,
        completed_bytes: int,
        known_total: int,
        download_ceiling: float,
    ) -> int:
        """Use wget's native transfer engine while keeping launcher semantics."""
        staging_dir = destination.parent / ".dsnn-downloads"
        staging_dir.mkdir(parents=True, exist_ok=True)
        # API URLs have query strings, and redirects can supply another name.
        # Give wget the exact path that progress, verification and resume use.
        staging_file = staging_dir / (destination.name + ".part")
        if staging_file.with_name(staging_file.name + ".aria2").exists():
            raise RuntimeError("This segmented download needs aria2 to resume safely; install aria2 or use the updated image.")
        if partial.exists():
            os.replace(partial, staging_file)

        # Older builds let wget include the query (and token) in its filename.
        # Recover completed transfers without fetching multi-GB files again.
        if not staging_file.exists() and expected_size and expected_sha:
            legacy_name = filename_from_url(url)
            request_query = {
                key: value for key, value in parse_qsl(urlsplit(url).query)
                if key.lower() != "token"
            }
            for candidate in staging_dir.iterdir():
                basename, _separator, query = candidate.name.partition("?")
                if basename != legacy_name or not candidate.is_file():
                    continue
                candidate_query = {
                    key: value for key, value in parse_qsl(query)
                    if key.lower() != "token"
                }
                if candidate_query != request_query or candidate.stat().st_size != expected_size:
                    continue
                self.check_cancelled()
                self.update(message=f"Verifying previously downloaded {name}…")
                if await asyncio.to_thread(file_sha256, candidate) != expected_sha:
                    continue
                os.replace(candidate, destination)
                self.update(
                    message=f"{name} recovered from a previous download.",
                    file_downloaded_bytes=expected_size,
                    file_total_bytes=expected_size,
                    downloaded_bytes=completed_bytes + expected_size,
                    bytes_per_second=0,
                    percent=((index + 1) / max(file_count, 1)) * download_ceiling,
                )
                return expected_size

        started = time.monotonic()
        self.update(
            stage="downloading",
            message=f"Downloading {name}…",
            current_file=name,
            file_index=index + 1,
            file_downloaded_bytes=staging_file.stat().st_size if staging_file.exists() else 0,
            file_total_bytes=expected_size,
        )
        process = await asyncio.create_subprocess_exec(
            *wget_command(
                url, headers, destination_dir=staging_dir, resume=True,
                output_file=staging_file,
            ),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        wait_task = asyncio.create_task(process.communicate())
        try:
            while not wait_task.done():
                await asyncio.sleep(0.5)
                self.check_cancelled()
                current = staging_file.stat().st_size if staging_file.exists() else 0
                elapsed = max(time.monotonic() - started, 0.01)
                file_total = expected_size or current
                file_fraction = current / file_total if file_total else 0
                self.update(
                    file_downloaded_bytes=current,
                    file_total_bytes=file_total,
                    downloaded_bytes=completed_bytes + current,
                    total_bytes=known_total or file_total,
                    bytes_per_second=current / elapsed,
                    percent=((index + file_fraction) / max(file_count, 1))
                    * download_ceiling,
                )
        except InstallCancelled:
            process.terminate()
            await wait_task
            if staging_file.exists():
                os.replace(staging_file, partial)
            raise

        _stdout, stderr = await wait_task
        if process.returncode:
            if staging_file.exists():
                os.replace(staging_file, partial)
            detail = stderr.decode(errors="replace").strip().splitlines()
            raise RuntimeError(
                f"wget failed while downloading {name}: {detail[-1] if detail else 'unknown error'}"
            )
        if not staging_file.exists():
            raise RuntimeError(f"wget did not create a download for {name}.")

        os.replace(staging_file, partial)
        if expected_size and partial.stat().st_size != expected_size:
            raise RuntimeError(
                f"{name} has the wrong size after download; it was left as a .part file."
            )
        if expected_sha:
            self.update(message=f"Verifying {name}…", bytes_per_second=0)
            actual_sha = await asyncio.to_thread(file_sha256, partial)
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"Checksum verification failed for {name}; the .part file was retained."
                )
        os.replace(partial, destination)
        return destination.stat().st_size

    async def _run_process(self, *command: str | Path, timeout=None, cwd=None, env=None) -> tuple[int, str]:
        """Run an installer command with cancellation and a bounded wait."""
        self.check_cancelled()
        started = time.monotonic()
        process = await asyncio.create_subprocess_exec(
            *(str(part) for part in command),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT, cwd=cwd, env=mirrors.process_environment(env),
        )
        communicate = asyncio.create_task(process.communicate())
        cancellation = asyncio.create_task(self.cancel_event.wait())
        try:
            done, _pending = await asyncio.wait(
                {communicate, cancellation},
                timeout=timeout if timeout is not None else process_timeout(command),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancellation in done:
                await self._stop_process(process)
                await communicate
                raise InstallCancelled()
            if communicate not in done:
                await self._stop_process(process)
                output, _ = await communicate
                detail = output.decode(errors="replace")[-300:]
                raise ProcessTimedOut(
                    f"Command timed out after {human_seconds(timeout if timeout is not None else process_timeout(command))}: {detail}"
                )
            output, _ = await communicate
            return process.returncode or 0, output.decode(errors="replace")
        finally:
            cancellation.cancel()
            await asyncio.gather(cancellation, return_exceptions=True)
            self.record_diagnostic("command", str(command[0]), started)

    async def _apply_model_links(self, links: list[dict[str, Any]]) -> None:
        """Expose downloaded models at private paths required by custom nodes."""
        for link in links:
            source = safe_destination(str(link.get("source", "")))
            destination = safe_destination(str(link.get("destination", "")))
            if not source.is_relative_to((COMFYUI_DIR / "models").resolve()):
                raise RuntimeError("A model link source must be inside ComfyUI/models.")
            if not destination.is_relative_to((COMFYUI_DIR / "custom_nodes").resolve()):
                raise RuntimeError(
                    "A model link destination must be inside ComfyUI/custom_nodes."
                )
            if source.name != destination.name:
                raise RuntimeError("A model link may not rename its source file.")
            if not source.is_file():
                raise RuntimeError(f"Model link source is missing: {source.name}")
            if destination.exists() and destination.is_dir():
                raise RuntimeError(f"Model link destination is a directory: {destination}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not await asyncio.to_thread(link_or_copy, source, destination):
                raise RuntimeError(f"Could not place {source.name} for its custom node.")

    async def _install_custom_node(self, node: dict[str, Any]) -> None:
        if node.get("source") == "viggle_hf":
            destination = await viggle.install(
                node, self.node_directory, self._run_process,
                hf_download_environment(requires_token=False),
            )
        elif node.get("source") in {"prism_bundle", "prism_sr"}:
            destination = await prism.install(node, self.node_directory, self.node_run)
        elif node.get("source") == "image_bundle":
            destination = await prepare_bundled_node(node, self.node_directory)
        else:
            destination = await prepare_repository(node, self.node_directory, self.node_run)
        if node.get("repo", "").rstrip("/").removesuffix(".git").lower() == (
            "https://github.com/numz/comfyui-seedvr2_videoupscaler"
        ):
            repair_seedvr_optional_imports(destination)
        elif node.get("repo", "").rstrip("/").removesuffix(".git").lower() == (
            "https://github.com/ltdrdata/comfyui-impact-pack"
        ):
            repair_impact_frontend(destination)
        self.state.restart_required = True
        requirements = destination / "requirements.txt"
        if node.get("install_requirements", True) and requirements.is_file():
            python = self.node_python
            if not python.exists():
                raise RuntimeError(f"ComfyUI's Python environment is not ready: {COMFYUI_VENV}")
            with (runtime_controller.requirements(requirements) if self.isolated else nullcontext(requirements)) as reviewed_requirements:
                returncode, output = await install_node_requirements(
                    reviewed_requirements, python, self.node_run, needs_build_isolation,
                    extra_index_url=str(node.get("requirements_extra_index_url") or "").strip(),
                )
            if returncode:
                raise RuntimeError(f"Dependencies failed for {node['name']}: {output[-1500:]}")
        if node.get("source") == "prism_bundle":
            await prism.check_opencv(self.node_python, self.node_run)
        await install_reviewed_post_install(
            node, destination, self.node_python,
            self.node_run, SOURCE_ROOT / "launcher" / "requirements" / "krast-vision.txt",
        )

    async def _ensure_system_packages(self, packages: list[str]) -> None:
        if not packages:
            return
        await ensure_system_tools(
            packages, self.node_run,
            lambda message: self.update(stage="installing", message=message, bytes_per_second=0),
        )

    async def _verify_custom_nodes(self, nodes: list[dict[str, Any]]) -> dict[str, Any]:
        if not nodes:
            return {}
        self.check_cancelled()
        self.update(stage="verifying", message="Verifying custom nodes in ComfyUI…", bytes_per_second=0)
        try:
            async with httpx.AsyncClient(timeout=60) as client:
                response = await client.get(f"{COMFYUI_LOCAL_URL}/object_info")
                response.raise_for_status()
                registry = response.json()
                if any(n["name"] == "comfyui-websocket-reconnect-fix" for n in nodes):
                    # This pack registers a health route instead of a node class.
                    probe = await client.get(f"{COMFYUI_LOCAL_URL}/websocket_reconnect_fix")
                    if probe.status_code == 200 and probe.json() == {} and isinstance(registry, dict):
                        registry["/websocket_reconnect_fix"] = {}
            if not isinstance(registry, dict) or not registry:
                raise ValueError("ComfyUI returned an empty node registry")
        except (httpx.HTTPError, ValueError) as exc:
            raise RuntimeError(
                "Could not verify custom nodes in ComfyUI. Setup is not ready; "
                "check the ComfyUI service and rerun setup."
            ) from exc
        checks = node_registration_checks(nodes, registry)
        for check in checks:
            if check["name"] in self.node_failures:
                check.update(status="error", message=self.node_failures[check["name"]])
        self.update(node_checks=checks)
        failures = [check for check in checks if check["status"] != "verified"]
        if failures:
            names = "; ".join(f"{check['name']}: {check['message']}" for check in failures)
            raise RuntimeError("Custom nodes are not ready. " + names)
        return registry

    async def _install_custom_nodes(
        self, nodes: list[dict[str, Any]], *, before_transfer: bool = False
    ) -> None:
        self.node_directory.mkdir(parents=True, exist_ok=True)
        self.node_failures.clear()
        checks = [{"name": node["name"], "status": "pending", "message": "Waiting to install."}
                  for node in nodes]
        self.update(node_checks=checks)
        for index, node in enumerate(nodes):
            self.check_cancelled()
            name = node["name"]
            self.update(stage="installing", message=f"Installing custom node {name}…",
                        current_file=name, file_index=index + 1, file_count=len(nodes),
                        percent=0 if before_transfer else 88 + (index / max(len(nodes), 1)) * 10,
                        bytes_per_second=0)
            for attempt in range(2):
                try:
                    await self._install_custom_node(node)
                    checks[index].update(status="installed", message="Installed; awaiting ComfyUI verification.")
                    break
                except InstallCancelled:
                    raise
                except Exception as exc:
                    if attempt == 0 and any(marker in str(exc).lower() for marker in _NETWORK_FAILURE_MARKERS):
                        self.update(message=f"Retrying {name} after a network error…")
                        await asyncio.sleep(2)
                        self.check_cancelled()
                        continue
                    self.node_failures[name] = str(exc)
                    checks[index].update(status="error", message=str(exc))
                    self.add_warning(f"{name}: {exc}")
                    break
            self.update(node_checks=checks)
        if before_transfer:
            self.update(current_file=None, file_index=0, file_count=0)
        else:
            self.update(percent=99, message="Finishing workflow setup…")


def mark_comfy_restart_complete() -> None:
    controller.state.restart_required = False
    for item in custom_node_controller.items.values():
        if item.restart_required:
            item.restart_required = False
            item.updated_at = utc_now()


comfy_service_controller = ComfyServiceController()
controller = JobController()
custom_model_controller = CustomModelController()
custom_node_controller = CustomNodeController()


@asynccontextmanager
async def lifespan(_app):
    try:
        yield
    finally:
        await openjutsu.services.stop()


app = FastAPI(
    lifespan=lifespan,
    title="dsnn Model Grabber",
    version="1.6.0",
    docs_url=None,
    redoc_url=None,
)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "catalog": CATALOG_PATH.exists(),
        "comfyui": COMFYUI_DIR.exists(),
    }


@app.get("/api/network-settings")
async def network_settings() -> dict[str, Any]:
    return mirrors.configuration()


@app.put("/api/network-settings")
async def update_network_settings(request: NetworkSettingsRequest) -> dict[str, Any]:
    busy = any(task and not task.done() for task in (
        controller.task, custom_model_controller.worker_task,
        custom_node_controller.worker_task, comfy_service_controller.task,
    ))
    if busy:
        raise HTTPException(status_code=409, detail="Wait for active downloads and installations to finish before changing mirror mode.")
    try:
        return mirrors.save(request.use_mirror)
    except (RuntimeError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/catalog")
async def catalog() -> dict[str, Any]:
    try:
        return public_catalog()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/status")
async def status() -> dict[str, Any]:
    state = controller.state.export()
    if openjutsu.services.active():
        state["openjutsu_url"] = (
            "/api/openjutsu/open" if openjutsu.services.tickets else openjutsu_public_url()
        )
        state["openjutsu_ready"] = True
    return state


@app.get("/api/openjutsu/open")
async def open_installed_app(request: Request):
    url = openjutsu_public_url()
    return openjutsu.services.launch(request, url)


@app.get("/api/diagnostics")
async def diagnostics() -> dict[str, Any]:
    """Recent timings only; intentionally excludes URLs, paths, and credentials."""
    return {"records": list(controller.diagnostics), "runtime_profile": dict(runtime_controller.report)}


@app.get("/api/diagnostics/report", response_class=PlainTextResponse)
async def diagnostics_report() -> str:
    records = list(controller.diagnostics)
    if not records:
        return "No installer diagnostics have been recorded yet.\n"
    lines = ["dsnn Model Grabber diagnostics", ""]
    if runtime_controller.report.get("profile"):
        lines.extend(["Runtime: " + str(runtime_controller.report["profile"]),
                      "Runtime phase: " + str(runtime_controller.report.get("phase", "unknown")),
                      "Versions: " + json.dumps(runtime_controller.report.get("versions", {}), sort_keys=True), ""])
    for record in records:
        lines.append(
            f"{record['phase']}: {record['label']} — "
            f"{human_seconds(float(record['seconds']))} ({record['result']})"
        )
    return "\n".join(lines) + "\n"


@app.post("/api/install/{workflow_id}")
async def install(
    workflow_id: str, browser: Request, response: Response,
    request: WorkflowInstallRequest | None = None
) -> dict[str, Any]:
    catalog_data = load_catalog()
    workflow = next(
        (item for item in catalog_data["workflows"] if item["id"] == workflow_id),
        None,
    )
    if not workflow:
        raise HTTPException(status_code=404, detail="Workflow not found.")
    selected = request.selected_resources if request else None
    automatic = workflow_id == openjutsu.ID and not os.getenv("OPENJUTSU_PASSWORD")
    if automatic:
        openjutsu.services.check_install(browser)
    state = await controller.start(workflow_with_selected_resources(workflow, selected))
    if automatic:
        openjutsu.services.remember_browser(browser, response)
    return state


@app.post("/api/cancel")
async def cancel() -> dict[str, Any]:
    return await controller.cancel()


@app.get("/api/comfy-restart")
async def comfy_restart_status() -> dict[str, Any]:
    return comfy_service_controller.state.export()


@app.post("/api/comfy-restart")
async def restart_comfy() -> dict[str, Any]:
    if comfy_service_controller.task and not comfy_service_controller.task.done():
        return comfy_service_controller.state.export()
    busy = any(
        task and not task.done()
        for task in (
            controller.task,
            custom_model_controller.worker_task,
            custom_node_controller.worker_task,
        )
    )
    if busy:
        raise HTTPException(
            status_code=409,
            detail="Wait for the current installation queue to finish before restarting ComfyUI.",
        )
    return await comfy_service_controller.start()


@app.get("/api/custom-models")
async def custom_models() -> dict[str, Any]:
    return custom_model_controller.snapshot()


@app.post("/api/custom-models")
async def add_custom_model(request: CustomModelRequest) -> dict[str, Any]:
    try:
        return await custom_model_controller.enqueue(request.url, request.location)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/custom-nodes")
async def custom_nodes() -> dict[str, Any]:
    return custom_node_controller.snapshot()


@app.post("/api/custom-nodes")
async def add_custom_node(request: CustomNodeRequest) -> dict[str, Any]:
    if controller.task and not controller.task.done():
        raise HTTPException(status_code=409, detail="Wait for workflow setup to finish before installing another custom node.")
    try:
        return await custom_node_controller.enqueue(request.url)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> FileResponse:
    return FileResponse(STATIC_DIR / "logo.png", media_type="image/png")


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
