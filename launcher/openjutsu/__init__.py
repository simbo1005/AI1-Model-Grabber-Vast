"""Versioned OpenJutsu install. Its npm tree and API proxy never touch ComfyUI's venv."""
from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path
import secrets
import shutil
import signal
import sys
import tempfile

import httpx

from launcher.node_setup import install_requirements

ID = "openjutsu-genjutsu"
ASSETS = Path(__file__).resolve().parent
REPO = "https://github.com/D3voz/openjutsu.git"
REV = "7fe118bb5a61fcfac0148e1bfea3dd29884dbf26"
PROXY = "http://127.0.0.1:8189"
OPTIONS = {
    "fastforks": "FastForks 0.5 · Metric3D Large normals (non-commercial)",
    "ideogram": "Ideogram 4.6 editor + Magic Prompt (requires HF access)",
    "ayvae": "Steppe · AyVAE preview + translator",
    "steppe_video": "Steppe · H3 video upscaling and 48 fps",
    "rank64": "SolarRenderer · Rank 64 pair",
}


def installation(comfy):
    digest = hashlib.sha256(REV.encode())
    for name in ("web.patch", "dsnn.ts", "export.ts", "__init__.py"):
        digest.update((ASSETS / name).read_bytes())
    return comfy.parent / ".dsnn-openjutsu" / digest.hexdigest()[:16]


def environment(root):
    # No provider tokens, Git credentials or inherited Python search paths in npm/Next.
    env = {k: os.environ[k] for k in ("LANG", "LC_ALL", "TMPDIR", "SSL_CERT_FILE",
                                     "REQUESTS_CA_BUNDLE") if k in os.environ}
    return dict(env, PATH=f"{root}/env/bin:/usr/local/bin:/usr/bin:/bin",
                HOME=str(root), NEXT_TELEMETRY_DISABLED="1", PYTHONNOUSERSITE="1")


def password(root):
    supplied = os.getenv("OPENJUTSU_PASSWORD")
    if supplied:
        if len(supplied) < 12:
            raise RuntimeError("Set OPENJUTSU_PASSWORD to at least 12 characters.")
        return supplied
    path = root.parent / "password"
    if not path.exists():
        with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
            out.write(secrets.token_urlsafe(24) + "\n")
    secret = path.read_text().strip()
    if len(secret) < 12:
        raise RuntimeError(f"Invalid OpenJutsu password file at {path}.")
    return secret


def selected(plan):
    return {f["option"] for f in plan["files"] if f.get("option")}


def check_files(plan, comfy):
    missing = []
    for item in plan["files"]:
        path = comfy / item["destination"]
        if not path.is_file() or path.stat().st_size != item["size_bytes"]:
            missing.append(path.name)
    if missing:
        raise RuntimeError("OpenJutsu is missing selected files. Check HF_TOKEN and model access, "
                           "then rerun setup: " + ", ".join(missing))


async def build(root, run, progress):
    if (root / ".built").is_file() and (root / "app/.next/BUILD_ID").is_file():
        return
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    env = environment(root)
    tools = root / "env/bin"

    async def command(*args, cwd=root, timeout=600):
        code, output = await run(*args, cwd=cwd, timeout=timeout, env=env)
        if code:
            raise RuntimeError(f"OpenJutsu {Path(args[0]).name} failed: {output[-1200:]}")

    progress("Installing the isolated OpenJutsu web runtime…")
    await command(sys.executable, "-m", "venv", "--without-pip", root / "env")
    await command(sys.executable, "-m", "pip", "--python", tools / "python", "install",
                  "--disable-pip-version-check", "nodejs-wheel==24.19.0", "comfy-api-proxy==0.1.6")
    # Keep incomplete installs out of the service path. The venv stays at its
    # final path because its entry points contain absolute shebangs.
    with tempfile.TemporaryDirectory(prefix="stage-", dir=root) as staging:
        app = Path(staging) / "app"
        await command("git", "init", "-q", app)
        await command("git", "fetch", "--no-tags", "--depth=1", REPO, REV, cwd=app)
        await command("git", "checkout", "--detach", REV, cwd=app)
        await command("git", "apply", ASSETS / "web.patch", cwd=app)
        shutil.copyfile(ASSETS / "dsnn.ts", app / "lib/dsnn.ts")
        shutil.copyfile(ASSETS / "export.ts", app / "export.ts")
        await command(tools / "python", "patch_proxy.py", cwd=app)
        await command(tools / "node", "--experimental-strip-types", "export.ts", cwd=app)
        progress("Building OpenJutsu and checking the workflow exports…")
        await command(tools / "npm", "ci", "--ignore-scripts", "--no-audit", "--no-fund", cwd=app)
        await command(tools / "npm", "run", "build", "--", "--webpack", cwd=app, timeout=1200)
        if (root / "app").exists():
            (root / "app").rename(Path(staging) / "previous")
        app.rename(root / "app")
        (root / ".built").touch()


async def patch_solar(repo, patch, run):
    if not (repo / "comfyui/nodes.py").is_file():
        raise RuntimeError("SolarRenderer is missing. Check its installation above.")
    code, _ = await run("git", "apply", "--reverse", "--check", patch, cwd=repo)
    if code:
        code, message = await run("git", "apply", patch, cwd=repo)
        if code:
            raise RuntimeError("OpenJutsu long-clip patch failed: " + message[-600:])


def install_graphs(root, comfy, options):
    folder = comfy / "user/default/workflows/Openjutsu-Genjutsu Testing"
    folder.mkdir(exist_ok=True, parents=True)
    for graph in (root / "app/exports").glob("*.api.json"):
        if "ideogram" in graph.name and "ideogram" not in options:
            continue
        target = folder / graph.name
        if target.exists() and target.read_bytes() != graph.read_bytes():
            target = folder / f"{graph.stem}-{root.name}.json"
        if not target.exists():
            shutil.copyfile(graph, target)


async def prepare(job, plan, comfy):
    check_files(plan, comfy)
    root = installation(comfy)
    options = selected(plan)
    run = job.node_run
    nodes = job.node_directory

    def progress(message):
        job.update(stage="installing", current_file=None, message=message, bytes_per_second=0)

    if "fastforks" in options:
        progress("Installing FastForks 0.5 for Metric3D Large…")
        code, output = await install_requirements(ASSETS / "fastforks.txt", job.node_python,
                                                  run, lambda _: False)
        if not code:
            code, output = await run(job.node_python, "-c", "from fastforks import load")
        if code:
            raise RuntimeError("FastForks setup failed: " + output[-1000:])
        shutil.copyfile(ASSETS / "fastforks_node.py", nodes / "DSNNFastForksNormals.py")
    await build(root, run, progress)
    await patch_solar(nodes / "SolarRenderer", root / "app/patches/solarrenderer-long-clips.patch", run)
    install_graphs(root, comfy, options)


class Services:
    def __init__(self):
        self.children = []
        self.ready = False
        self.login = ""

    def active(self):
        return self.ready and len(self.children) == 2 and all(p.returncode is None for p in self.children)

    async def stop(self):
        self.ready = False
        for child in reversed(self.children):
            try:
                os.killpg(child.pid, signal.SIGTERM)
                await asyncio.wait_for(child.wait(), 5)
            except asyncio.TimeoutError:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await child.wait()
            except ProcessLookupError:
                pass
        self.children.clear()

    async def start(self, comfy, local, plan, cancelled):
        await self.stop()
        root = installation(comfy)
        tools = root / "env/bin"
        env = environment(root)
        secret = password(root)
        hint = "your template password" if os.getenv("OPENJUTSU_PASSWORD") else f"run cat {root.parent}/password in the terminal for the password"
        self.login = "OpenJutsu · HTTP 3036 · username openjutsu · " + hint
        try:
            async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
                async def start_one(cmd, variables, url, expected):
                    with (root / "services.log").open("ab") as log:
                        child = await asyncio.create_subprocess_exec(
                            *map(str, cmd), cwd=root / "app", env=variables, start_new_session=True,
                            stdout=log, stderr=asyncio.subprocess.STDOUT)
                    self.children.append(child)
                    for _ in range(90):
                        await asyncio.sleep(.5)
                        cancelled()
                        if any(p.returncode is not None for p in self.children):
                            break
                        try:
                            reply = await client.get(url)
                            if reply.status_code == expected:
                                return
                        except httpx.RequestError:
                            pass
                    raise RuntimeError(f"OpenJutsu service failed at {url}. See {root}/services.log.")

                await start_one([tools / "comfy-api-proxy", "run", "--host", "127.0.0.1",
                                 "--port", "8189", "--comfyui", local, "--comfyui-base-dir", comfy,
                                 "--state-dir", root / "state", "--max-upload-mb", "500"],
                                env, PROXY + "/api/v2/health", 200)
                options = {"DSNN_" + k.upper(): "1" for k in selected(plan)}
                web_env = dict(env, **options, OPENJUTSU_PASSWORD=secret, COMFY_BASE_URL=PROXY,
                               COMFYUI_URL=local, NODE_ENV="production")
                await start_one([tools / "node", "node_modules/next/dist/bin/next", "start",
                                 "-H", "0.0.0.0", "-p", "3036"], web_env, "http://127.0.0.1:3036/", 401)
                self.ready = True
        except BaseException:
            await self.stop()
            raise


services = Services()
