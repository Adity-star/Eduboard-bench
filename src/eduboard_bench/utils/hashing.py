"""Stable hashes for dataset manifests."""

import hashlib
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    digest.update(data)
    return digest.hexdigest()
