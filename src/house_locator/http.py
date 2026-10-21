"""Thin HTTP helpers: a shared client and a cached download."""

from __future__ import annotations

from pathlib import Path

import httpx

from .config import USER_AGENT


def client(timeout: float = 120.0) -> httpx.Client:
    return httpx.Client(
        follow_redirects=True,
        timeout=timeout,
        headers={"User-Agent": USER_AGENT},
    )


def download(url: str, dest: Path, *, force: bool = False) -> Path | None:
    """Stream `url` to `dest`. Returns the path, or None on HTTP 404.

    Existing files are reused unless `force` is set. Any other HTTP error raises.
    """
    if dest.exists() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with client() as c, c.stream("GET", url) as r:
        if r.status_code == 404:
            return None
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)
    tmp.replace(dest)
    return dest
