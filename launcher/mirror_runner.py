"""Route network operations in a separately hash-verified node installer."""
from __future__ import annotations

from pathlib import Path
import runpy
import subprocess
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from launcher import mirrors


def run_script(path: str) -> None:
    original_open = urllib.request.urlopen
    original_run = subprocess.run
    original_argv = sys.argv

    def urlopen(request, *args, **kwargs):
        if isinstance(request, urllib.request.Request):
            url, headers = mirrors.request(request.full_url, dict(request.header_items()))
            if url != request.full_url:
                request = urllib.request.Request(url, data=request.data,
                                                 headers=headers, method=request.get_method())
        elif isinstance(request, str):
            request = mirrors.request(request)[0]
        return original_open(request, *args, **kwargs)

    def command(arguments, *args, **kwargs):
        if isinstance(arguments, (tuple, list)):
            arguments = [mirrors.request(part)[0] if isinstance(part, str)
                         and part.startswith('https://') else part for part in arguments]
        return original_run(arguments, *args, **kwargs)

    try:
        urllib.request.urlopen = urlopen
        subprocess.run = command
        sys.argv = [path]
        runpy.run_path(path, run_name='__main__')
    finally:
        urllib.request.urlopen = original_open
        subprocess.run = original_run
        sys.argv = original_argv


if __name__ == '__main__':
    run_script(sys.argv[1])
