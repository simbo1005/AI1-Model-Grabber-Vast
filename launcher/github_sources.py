"""Fetch the two pinned source trees that used to fail during OpenJutsu setup."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import NamedTuple

from launcher import mirrors


class Source(NamedTuple):
    repo: str
    revision: str
    archive_sha256: str


OPENJUTSU = Source(
    "D3voz/openjutsu", "7fe118bb5a61fcfac0148e1bfea3dd29884dbf26",
    "af35cdf1471de4ae08afc8cf3ea555a0eadbb01f06a37f60f2e9b220caf92160",
)
SAM2 = Source(
    "facebookresearch/sam2", "2b90b9f5ceec907a1c18123530e92e794ad901a4",
    "1f2fbfad3ffa38110368abac76c6ef9df9c282a66d5c2807bc94abf4d2fb30f8",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


async def stage_source(source: Source, target: Path, run) -> None:
    """Use only a fresh directory inside the caller's temporary staging area."""
    target.mkdir()
    archive = target.with_suffix(".tar.gz")
    url, _ = mirrors.request(
        f"https://codeload.github.com/{source.repo}/tar.gz/{source.revision}"
    )
    try:
        # Keep the launcher's cancellation, timeouts and isolated environment.
        code, detail = await run(
            "curl", "-q", "--http1.1", "--fail", "--silent", "--show-error",
            "--location", "--proto", "=https", "--connect-timeout", "15",
            "--max-time", "150", "--retry", "2", "--retry-all-errors",
            "--retry-delay", "2", "--max-filesize", "100000000",
            "--output", archive, url,
        )
    except FileNotFoundError:
        code, detail = 1, "curl unavailable"
    if not code:
        if archive.is_file() and _sha256(archive) == source.archive_sha256:
            code, output = await run(
                "tar", "-xzf", archive, "--strip-components=1", "-C", target,
            )
            if code:
                raise RuntimeError(f"Could not extract {source.repo}: {output[-500:]}")
            return
        detail = "archive SHA-256 mismatch"

    # GitHub can regenerate tarballs. Never unpack unverified bytes or switch
    # to the default branch. Fetch one complete tree without lazy blob fetches.
    for command in (
        ("init", "-q"),
        ("fetch", "--no-tags", "--depth=1", f"https://github.com/{source.repo}.git", source.revision),
        ("checkout", "--detach", source.revision),
    ):
        code, output = await run("git", "-C", target, "-c", "http.version=HTTP/1.1", *command)
        if code:
            raise RuntimeError(
                f"{source.repo} archive unavailable ({detail[-300:].strip()}). "
                f"Git {command[0]} also failed: {output[-700:]}"
            )
