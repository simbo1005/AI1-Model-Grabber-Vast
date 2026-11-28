"""Opt-in regional download routing; original catalog identities stay intact."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

HF_HOSTS = {'huggingface.co', 'www.huggingface.co'}
GITHUB_HOSTS = {'github.com', 'api.github.com', 'raw.githubusercontent.com',
                'codeload.github.com', 'objects.githubusercontent.com',
                'release-assets.githubusercontent.com'}
CIVITAI_HOSTS = {'civitai.com', 'www.civitai.com', 'civitai.red', 'civitai.green'}
SECRET_QUERY = {'token', 'access_token', 'api_key', 'apikey', 'key'}


def flag(name: str, default=False) -> bool:
    return os.getenv(name, '1' if default else '0').strip().lower() in {'1','true','yes','on'}


def settings_path() -> Path:
    return Path(os.getenv('DSNN_NETWORK_SETTINGS', '/workspace/.dsnn/network.json'))


def enabled() -> bool:
    path = settings_path()
    if path.exists():
        try:
            data = json.loads(path.read_text())
            if type(data.get('use_mirror')) is not bool:
                raise ValueError()
            return data['use_mirror']
        except (OSError, ValueError, TypeError, AttributeError):
            raise RuntimeError('Invalid mirror settings file; repair DSNN_NETWORK_SETTINGS.') from None
    return flag('DSNN_USE_MIRROR')


def endpoint(name: str, default='') -> str:
    value = os.getenv(name, default).strip().rstrip('/')
    if not value:
        return ''
    parts = urlsplit(value)
    if (parts.scheme != 'https' or not parts.hostname or parts.username or parts.password
            or parts.query or parts.fragment or any(c.isspace() for c in value)):
        raise RuntimeError(name + ' must be an HTTPS base URL without credentials or a query.')
    return value


def configuration() -> dict:
    return {'use_mirror': enabled(),
            'huggingface': endpoint('DSNN_HF_MIRROR', 'https://hf-mirror.com'),
            'github': endpoint('DSNN_GITHUB_MIRROR', 'https://gh-proxy.org'),
            'civitai': endpoint('DSNN_CIVITAI_MIRROR'),
            'send_tokens': flag('DSNN_MIRROR_SEND_TOKENS')}


def save(use_mirror: bool) -> dict:
    if type(use_mirror) is not bool:
        raise RuntimeError('use_mirror must be true or false.')
    configuration()  # Validate operator-supplied endpoints before saving.
    path = settings_path(); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.network-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as handle:
            json.dump({'use_mirror': use_mirror}, handle)
            handle.write('\n')
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return configuration()


def canonical_hf_url(url: str) -> str:
    if not enabled():
        return url
    base = endpoint('DSNN_HF_MIRROR', 'https://hf-mirror.com')
    if url.startswith(base + '/'):
        return 'https://huggingface.co/' + url[len(base)+1:]
    return url


def request(url: str, headers: dict | None = None) -> tuple[str, dict]:
    headers = dict(headers or {})
    if not enabled():
        return url, headers
    parts = urlsplit(url); host = (parts.hostname or '').lower()
    if parts.username or parts.password:
        raise RuntimeError('Mirror requests cannot contain embedded credentials.')
    if host in HF_HOSTS:
        target = endpoint('DSNN_HF_MIRROR', 'https://hf-mirror.com') + parts.path
    elif host in GITHUB_HOSTS:
        target = endpoint('DSNN_GITHUB_MIRROR', 'https://gh-proxy.org') + '/' + urlunsplit((parts.scheme,parts.netloc,parts.path,'',''))
    elif host in CIVITAI_HOSTS:
        base = endpoint('DSNN_CIVITAI_MIRROR')
        if not base:
            raise RuntimeError('No mirror is configured for this Civitai file. Add an identical HF copy to DSNN_MIRROR_MAP, configure DSNN_CIVITAI_MIRROR, or turn off Use mirror.')
        target = base + parts.path
    else:
        return url, headers
    query = parse_qsl(parts.query, keep_blank_values=True)
    has_secret = any(k.lower() in SECRET_QUERY for k,v in query) or any(k.lower() in {'authorization','cookie'} for k in headers)
    if has_secret and host in GITHUB_HOSTS:
        raise RuntimeError('GitHub proxy downloads are public-only; use direct access for authenticated GitHub resources.')
    if has_secret and not flag('DSNN_MIRROR_SEND_TOKENS'):
        raise RuntimeError('This request needs credentials on a third-party mirror. Configure a trusted mirror and DSNN_MIRROR_SEND_TOKENS=1, or use a public HF copy without credentials.')
    if query:
        target += '?' + urlencode(query)
    return target, headers


def file_spec(spec: dict, catalog: dict) -> dict:
    """Prefer a catalog HF copy with the SAME full SHA256, never a lookalike."""
    if not enabled() or (urlsplit(spec.get('url','')).hostname or '').lower() not in CIVITAI_HOSTS:
        return spec
    checksum = spec.get('sha256','').lower()
    if re.fullmatch('[a-f0-9]{64}', checksum):
        for workflow in catalog.get('workflows', []):
            for candidate in workflow.get('files', []):
                if (candidate.get('sha256','').lower() == checksum
                        and candidate.get('size_bytes') == spec.get('size_bytes')
                        and (urlsplit(candidate.get('url','')).hostname or '').lower() in HF_HOSTS):
                    return {**spec, 'url':candidate['url'], 'auth':candidate.get('auth','none')}
    path = Path(os.getenv('DSNN_MIRROR_MAP', '/workspace/.dsnn/mirror-map.json'))
    if path.is_file():
        try:
            mapping=json.loads(path.read_text()); alternate=mapping.get(checksum) or mapping.get(spec['url'])
        except (ValueError, AttributeError, OSError):
            raise RuntimeError('Invalid DSNN_MIRROR_MAP JSON object.') from None
        if alternate:
            # Only public HF copies: the existing catalog checksum/size are
            # retained and checked after download, including custom filenames.
            if not isinstance(alternate,str) or urlsplit(alternate).hostname not in HF_HOSTS or '/resolve/' not in alternate:
                raise RuntimeError('DSNN_MIRROR_MAP entries must be public Hugging Face resolve URLs.')
            return {**spec,'url':alternate,'auth':'none'}
    # Surface a useful failure before token lookup or the first network timeout.
    if not endpoint('DSNN_CIVITAI_MIRROR'):
        request(spec['url'])
    return spec if flag('DSNN_MIRROR_SEND_TOKENS') else {**spec, 'auth':'none'}


def custom_source(url: str, catalog: dict) -> str:
    if not enabled() or urlsplit(url).hostname not in CIVITAI_HOSTS:
        return canonical_hf_url(url)
    parts=urlsplit(url); query=dict(parse_qsl(parts.query))
    for workflow in catalog.get('workflows',[]):
        for spec in workflow.get('files',[]):
            origin=urlsplit(spec.get('url',''))
            if (origin.hostname in CIVITAI_HOSTS and origin.path==parts.path
                    and dict(parse_qsl(origin.query)).get('fileId')==query.get('fileId')):
                return file_spec(spec,catalog)['url']
    return url


def hf_environment(environment: dict, *, requires_token=False) -> dict:
    if not enabled():
        return environment
    result=dict(environment)
    result['HF_ENDPOINT']=endpoint('DSNN_HF_MIRROR','https://hf-mirror.com')
    # Public mirrors may not implement Xet CAS endpoints reachable from China.
    # Use the same HF CLI with its HTTP path while mirror mode is enabled.
    result['HF_HUB_DISABLE_XET']='1'
    if not flag('DSNN_MIRROR_SEND_TOKENS'):
        if requires_token:
            raise RuntimeError('A private/gated HF file needs a trusted authenticated mirror. Set DSNN_MIRROR_SEND_TOKENS=1 for that mirror, or use a public copy.')
        for key in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN','HUGGINGFACE_HUB_TOKEN'):
            result.pop(key,None)
        result['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1'
    return result


_git_wrapper = None


def process_environment(environment=None) -> dict | None:
    global _git_wrapper
    if not enabled():
        return environment
    result=hf_environment(dict(os.environ if environment is None else environment))
    # Git's insteadOf also changes `remote get-url` output. Limit that config
    # to network commands so repository identity checks and nested installers
    # continue to see canonical GitHub origins on every rerun.
    if _git_wrapper is None:
        directory=Path(tempfile.mkdtemp(prefix='dsnn-mirror-git-'))
        _git_wrapper=directory/'git'
        _git_wrapper.write_bytes(Path(__file__).with_name('git_mirror.py').read_bytes())
        _git_wrapper.chmod(0o700)
    real=result.get('DSNN_REAL_GIT') or shutil.which('git',path=result.get('PATH'))
    if not real or Path(real).resolve()==_git_wrapper.resolve():
        raise RuntimeError('Could not find the real Git executable for mirror routing.')
    result['DSNN_REAL_GIT']=str(Path(real).resolve())
    result['DSNN_GIT_PROXY']=endpoint('DSNN_GITHUB_MIRROR','https://gh-proxy.org')
    paths=result.get('PATH','').split(os.pathsep)
    if str(_git_wrapper.parent) not in paths:
        result['PATH']=str(_git_wrapper.parent)+os.pathsep+result.get('PATH','')
    result['GIT_TERMINAL_PROMPT']='0'
    result.pop('GITHUB_TOKEN',None);result.pop('GH_TOKEN',None)
    return result
