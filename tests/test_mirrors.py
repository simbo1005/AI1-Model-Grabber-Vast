import asyncio
import hashlib
import io
import json
from pathlib import Path
import subprocess

import httpx
import pytest
from fastapi.testclient import TestClient

from launcher import mirrors, bootstrap, bundled_nodes
from launcher import app as grabber


@pytest.fixture(autouse=True)
def clean_settings(tmp_path, monkeypatch):
    for key in ('DSNN_USE_MIRROR','DSNN_HF_MIRROR','DSNN_GITHUB_MIRROR',
                'DSNN_CIVITAI_MIRROR','DSNN_MIRROR_SEND_TOKENS','DSNN_REGISTRY_MIRROR'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('DSNN_NETWORK_SETTINGS',str(tmp_path/'network.json'))
    monkeypatch.setenv('DSNN_MIRROR_MAP',str(tmp_path/'mapping.json'))


def test_default_mode_changes_nothing():
    env={'HF_XET_HIGH_PERFORMANCE':'1','HF_TOKEN':'test-only'}
    assert mirrors.hf_environment(env) is env
    assert mirrors.process_environment() is None
    assert mirrors.request('https://github.com/org/repo',{'Authorization':'fixture'}) == (
        'https://github.com/org/repo',{'Authorization':'fixture'})


def test_toggle_persists_and_overrides_template_default(monkeypatch):
    monkeypatch.setenv('DSNN_USE_MIRROR','1')
    assert mirrors.enabled()
    mirrors.save(False)
    assert not mirrors.enabled()
    mirrors.save(True)
    assert json.loads(mirrors.settings_path().read_text()) == {'use_mirror':True}
    assert mirrors.settings_path().stat().st_mode & 0o077 == 0


def test_settings_api_and_busy_guard(monkeypatch):
    with TestClient(grabber.app) as client:
        assert client.get('/api/network-settings').json()['use_mirror'] is False
        assert client.put('/api/network-settings',json={'use_mirror':True}).json()['use_mirror'] is True
        class Busy:
            def done(self):return False
        monkeypatch.setattr(grabber.controller,'task',Busy())
        assert client.put('/api/network-settings',json={'use_mirror':False}).status_code == 409
        assert mirrors.enabled()


def test_hf_cli_endpoint_without_implicit_token(monkeypatch):
    mirrors.save(True);monkeypatch.setenv('HF_TOKEN','secret-fixture')
    env=grabber.hf_download_environment(requires_token=False)
    assert env['HF_ENDPOINT']=='https://hf-mirror.com'
    assert env['HF_HUB_DISABLE_XET']=='1'
    assert env['HF_HUB_DISABLE_IMPLICIT_TOKEN']=='1'
    assert 'HF_TOKEN' not in env
    assert env['HF_XET_HIGH_PERFORMANCE']=='1'
    with pytest.raises(RuntimeError,match='private/gated'):
        mirrors.hf_environment(env,requires_token=True)
    monkeypatch.setenv('DSNN_MIRROR_SEND_TOKENS','1')
    assert grabber.hf_download_environment(requires_token=True)['HF_TOKEN']=='secret-fixture'


def test_mirror_url_still_uses_hf_cli():
    mirrors.save(True)
    url,_=mirrors.request('https://huggingface.co/datasets/owner/repo/resolve/abc/file.safetensors')
    reference=grabber.huggingface_file_reference(url)
    assert reference==('owner/repo','dataset','abc','file.safetensors')
    assert grabber.hf_download_command(reference,destination_dir=Path('/tmp/models'))[:2]==['hf','download']


@pytest.mark.parametrize('host',['github.com','raw.githubusercontent.com','api.github.com','codeload.github.com'])
def test_github_downloads_and_raw_sources_are_proxied(host):
    mirrors.save(True)
    url,_=mirrors.request(f'https://{host}/org/repo/file?x=1')
    assert url==f'https://gh-proxy.org/https://{host}/org/repo/file?x=1'


def test_git_rewrite_is_scoped_and_origin_stays_canonical(tmp_path):
    mirrors.save(True)
    env=mirrors.process_environment()
    real=env['DSNN_REAL_GIT']
    repo=tmp_path/'node'
    subprocess.run([real,'init',str(repo)],capture_output=True,check=True)
    subprocess.run([real,'-C',str(repo),'remote','add','origin','https://github.com/org/repo.git'],check=True)
    for environment in [env,mirrors.process_environment(env)]:
        result=subprocess.run(['git','-C',str(repo),'remote','get-url','origin'],
                              env=environment,capture_output=True,text=True,check=True)
        assert result.stdout.strip()=='https://github.com/org/repo.git'
    assert mirrors.process_environment({'GITHUB_TOKEN':'fixture'}).get('GITHUB_TOKEN') is None
    mirrors.save(False)
    assert mirrors.process_environment() is None


def test_git_proxy_config_is_added_only_inside_network_commands(tmp_path):
    mirrors.save(True)
    env=mirrors.process_environment()
    fake=tmp_path/'real-git'
    fake.write_text('#!/usr/bin/env python3\nimport os,json\nprint(json.dumps(dict(os.environ)))\n')
    fake.chmod(0o700);env['DSNN_REAL_GIT']=str(fake)
    result=subprocess.run(['git','clone','https://github.com/org/repo.git'],env=env,capture_output=True,text=True,check=True)
    network=json.loads(result.stdout)
    assert any(key.startswith('GIT_CONFIG_KEY_') and 'https://gh-proxy.org/https://github.com/' in value for key,value in network.items())
    assert int(network['GIT_CONFIG_COUNT']) == int(env.get('GIT_CONFIG_COUNT','0')) + 3


def test_matching_civitai_files_use_hf_without_a_civitai_token(monkeypatch):
    mirrors.save(True);monkeypatch.delenv('CIVITAI_TOKEN',raising=False)
    monkeypatch.delenv('CIVITAI_API_TOKEN',raising=False)
    catalog=grabber.load_catalog()
    resource=next(f for w in catalog['workflows'] if w['id']=='krqw2-1' for f in w['files'] if f['name']=='REDGPT FP8')
    alternate=mirrors.file_spec(resource,catalog)
    assert alternate['sha256']==resource['sha256'] and alternate['destination']==resource['destination']
    url,headers=grabber.tokenized_request(resource)
    assert url.startswith('https://hf-mirror.com/simbo926/dsnn-krea2-resources/')
    assert 'Authorization' not in headers


def test_civitai_without_mirror_fails_before_token_or_network():
    mirrors.save(True)
    with pytest.raises(RuntimeError,match='No mirror is configured'):
        mirrors.file_spec({'url':'https://civitai.com/api/download/models/1'}, {})


def test_custom_mapping_retains_integrity_and_installed_filename(monkeypatch):
    mirrors.save(True)
    spec={'url':'https://civitai.com/api/download/models/1','sha256':'a'*64,
          'size_bytes':123,'destination':'models/loras/original-name.safetensors','auth':'civitai'}
    Path(__import__('os').environ['DSNN_MIRROR_MAP']).write_text(json.dumps({'a'*64:'https://huggingface.co/user/repo/resolve/main/mirror.safetensors'}))
    result=mirrors.file_spec(spec,{})
    assert result['sha256']==spec['sha256'] and result['size_bytes']==123
    assert result['destination']==spec['destination'] and result['auth']=='none'


def test_civitai_operator_endpoint_does_not_receive_implicit_token(monkeypatch):
    mirrors.save(True);monkeypatch.setenv('DSNN_CIVITAI_MIRROR','https://trusted.example/civi')
    monkeypatch.setenv('CIVITAI_TOKEN','test-secret')
    url,headers=grabber.tokenized_request({'url':'https://civitai.com/api/download/models/1?fileId=2','auth':'civitai'})
    assert url=='https://trusted.example/civi/api/download/models/1?fileId=2'
    assert not headers.get('Authorization')
    monkeypatch.setenv('DSNN_MIRROR_SEND_TOKENS','1')
    assert 'token=test-secret' in grabber.tokenized_request({'url':'https://civitai.com/api/download/models/1','auth':'civitai'})[0]


@pytest.mark.parametrize('url,headers',[
    ('https://github.com/org/repo?token=fixture',{}),
    ('https://huggingface.co/a/b/resolve/main/file',{'Authorization':'Bearer fixture'}),
    ('https://user:password@github.com/org/repo',{}),
])
def test_credentials_are_not_forwarded_to_public_mirrors(url,headers):
    mirrors.save(True)
    with pytest.raises(RuntimeError,match='credentials|public-only'):
        mirrors.request(url,headers)


def test_unrelated_and_local_urls_are_untouched():
    mirrors.save(True)
    assert mirrors.request('http://127.0.0.1:8188/object_info')[0]=='http://127.0.0.1:8188/object_info'
    assert mirrors.request('https://notgithub.com/file')[0]=='https://notgithub.com/file'


def test_bootstrap_uses_mirror_without_github_token(monkeypatch):
    mirrors.save(True);monkeypatch.setenv('GITHUB_TOKEN','not-for-public-proxy')
    requests=[]
    def read(request,**kwargs):
        requests.append(request)
        return io.BytesIO(b'zip-fixture')
    monkeypatch.setattr(bootstrap.urllib.request,'urlopen',read)
    archive=bootstrap.github_archive()
    try:
        assert archive.read_bytes()==b'zip-fixture'
        assert requests[0].full_url.startswith('https://gh-proxy.org/https://api.github.com/repos/')
        assert requests[0].get_header('Authorization') is None
    finally:archive.unlink()


def test_pinned_node_bundle_uses_registry_mirror_and_checks_hash(monkeypatch):
    mirrors.save(True);content=b'small-node-layer'
    monkeypatch.setattr(bundled_nodes,'_layer_cache',None)
    monkeypatch.setattr(bundled_nodes,'LAYER','sha256:'+hashlib.sha256(content).hexdigest())
    original=httpx.AsyncClient
    def handler(request):
        assert request.url.host=='gh-proxy.org'
        assert request.url.path.startswith('/v2/docker/velmcomfy/')
        assert not request.headers.get('Authorization')
        return httpx.Response(200,content=content)
    transport=httpx.MockTransport(handler)
    monkeypatch.setattr(bundled_nodes.httpx,'AsyncClient',lambda **kwargs: original(transport=transport,**kwargs))
    assert asyncio.run(bundled_nodes.fetch_layer())==content


def test_reviewed_installer_routes_release_lookup_and_pip_wheel(tmp_path, monkeypatch):
    from launcher import mirror_runner
    mirrors.save(True)
    calls=[]
    def read(request,*args,**kwargs):
        calls.append(request.full_url)
        return io.BytesIO(b'[]')
    def command(args,*a,**kwargs):
        calls.append(args[-1])
        return subprocess.CompletedProcess(args,0)
    monkeypatch.setattr(mirror_runner.urllib.request,'urlopen',read)
    monkeypatch.setattr(mirror_runner.subprocess,'run',command)
    script=tmp_path/'reviewed.py'
    script.write_text("import urllib.request,subprocess\n"
                      "urllib.request.urlopen(urllib.request.Request('https://api.github.com/repos/o/r/releases'))\n"
                      "subprocess.run(['python','-m','pip','install','https://github.com/o/r/releases/download/v1/wheel.whl'])\n")
    mirror_runner.run_script(str(script))
    assert all(url.startswith('https://gh-proxy.org/https://') for url in calls)
    assert mirror_runner.urllib.request.urlopen is read
    assert mirror_runner.subprocess.run is command


def test_hf_token_opt_in_does_not_enable_github_token_forwarding(monkeypatch):
    mirrors.save(True);monkeypatch.setenv('DSNN_MIRROR_SEND_TOKENS','1')
    with pytest.raises(RuntimeError,match='public-only'):
        mirrors.request('https://api.github.com/repos/private/repo', {'Authorization':'Bearer github-fixture'})


def test_native_comfy_startup_removes_tokens_instead_of_only_updating_environment(tmp_path, monkeypatch):
    import importlib.util
    import os
    import sys
    path=Path(__file__).resolve().parents[1]/'docker/attention/launch.py'
    spec=importlib.util.spec_from_file_location('dsnn_native_mirror_test',path)
    native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    monkeypatch.setattr(os,'environ',dict(os.environ))
    monkeypatch.setattr(sys,'path',list(sys.path))
    mirrors.save(True)
    monkeypatch.setenv('HF_TOKEN','hf-native-fixture')
    monkeypatch.setenv('GITHUB_TOKEN','gh-native-fixture')
    monkeypatch.setattr(native,'ROOT',tmp_path/'no-bridge')
    (tmp_path/'main.py').write_text('pass\n')
    monkeypatch.setattr(sys,'argv',['launch.py','--base-directory',str(tmp_path)])
    def check_environment():
        assert os.environ.get('HF_ENDPOINT')=='https://hf-mirror.com'
        assert not os.environ.get('HF_TOKEN')
        assert not os.environ.get('GITHUB_TOKEN')
    monkeypatch.setattr(native,'ensure_attention',check_environment)
    native.main()
