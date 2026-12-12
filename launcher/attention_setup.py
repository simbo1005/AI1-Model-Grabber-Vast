"""Keep SageAttention safety settings active across ComfyUI Manager restarts."""
from pathlib import Path
from hashlib import sha256
from uuid import uuid4
import httpx

PRESTART = '''# DSNN SageAttention startup guard v1
from comfy.cli_args import args
if getattr(args, "use_sage_attention", False) and hasattr(args, "disable_cuda_graphs"):
    args.disable_cuda_graphs = True
    print("DSNN: SageAttention CUDA graph replay disabled before compiler initialization.")
'''
INIT = '''# DSNN SageAttention startup guard v1
import importlib.metadata
from aiohttp import web
from comfy.cli_args import args
from server import PromptServer

@PromptServer.instance.routes.get("/dsnn/attention")
async def attention_status(request):
    try:
        version = importlib.metadata.version("sageattention")
    except importlib.metadata.PackageNotFoundError:
        version = "missing"
    return web.json_response({
        "sage_enabled": bool(getattr(args, "use_sage_attention", False)),
        "sage_version": version,
        "cuda_graphs_disabled": bool(getattr(args, "disable_cuda_graphs", False)),
    })

NODE_CLASS_MAPPINGS = {}
'''


def install_guard(root):
    _install_guard_files(root, 'DSNN_Attention_Guard',
                         [('prestartup_script.py', PRESTART), ('__init__.py', INIT)])


def install_relay_guard(root):
    source = Path(__file__).with_name('relay_prestartup.py').read_text()
    package = _install_guard_files(root, 'DSNN_RelayVSR_Compat', [
        ('prestartup_script.py', source), ('__init__.py', 'NODE_CLASS_MAPPINGS = {}\n'),
    ])
    decoder = Path(__file__).with_name('relay_photo_decode.py').read_text()
    _install_guard_files(root, 'DSNN_RelayVSR_Photo', [
        ('decoder.py', decoder),
        ('__init__.py', 'from .decoder import register\nregister()\nNODE_CLASS_MAPPINGS = {}\n'),
    ])
    return package / 'prestartup_script.py'


_PREVIOUS_GUARDS = {
    ("DSNN_RelayVSR_Photo", "decoder.py"): {"2ade967df647ab4592b8a43baffa3d3c8989a164322de48e0f16b9a31bd81c18"}
}


def _install_guard_files(root, package_name, files):
    package = Path(root).resolve() / package_name
    if package.is_symlink():
        raise RuntimeError(f'{package_name} directory may not be a symlink')
    package.mkdir(parents=True, exist_ok=True)
    for name, data in files:
        path = package/name
        if path.is_symlink():
            raise RuntimeError(f'An existing {package_name} file was modified; preserving it: {name}')
        old = path.read_bytes() if path.exists() else None
        if old == data.encode():
            continue
        if old is not None and sha256(old).hexdigest() not in _PREVIOUS_GUARDS.get((package_name, name), ()):
            raise RuntimeError(f'An existing {package_name} file was modified; preserving it: {name}')
        temporary = path.with_name(name+'.'+uuid4().hex+'.part')
        try:
            with temporary.open('xb') as output:
                output.write(data.encode())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return package


async def verify_attention(url, *, client=None):
    owned = client is None
    client = client or httpx.AsyncClient(base_url=url, timeout=30)
    try:
        response = await client.get('/dsnn/attention')
        if response.status_code != 200:
            raise RuntimeError('ComfyUI did not load the SageAttention startup guard; restart ComfyUI and check its startup log.')
        state = response.json()
        if (state.get('sage_enabled') is not True
                or state.get('sage_version') != '2.2.0'
                or state.get('cuda_graphs_disabled') is not True):
            raise RuntimeError('ComfyUI is not running SageAttention 2.2.0 with CUDA graph replay disabled.')
    finally:
        if owned:
            await client.aclose()
