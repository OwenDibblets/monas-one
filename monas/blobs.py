"""Image blobs for chat: content-addressed files under <data>/chat/blobs.

The hub decides what a file is by its first bytes, never by what the client says. Only JPEG, PNG, WebP and GIF
are kept. A blob's id is the SHA-256 of its bytes (64 lowercase hex characters), so the same picture sent twice
is stored once and an id can never point outside the folder.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

MAX_BLOB = 8 * 1024 * 1024        # bytes per image
MAX_IMAGES = 4                    # images on one message
BLOB_ID_RE = re.compile(r"^[0-9a-f]{64}$")
TYPES = {"jpg": "image/jpeg", "png": "image/png", "webp": "image/webp", "gif": "image/gif"}
EXT_OF = {v: k for k, v in TYPES.items()}


def sniff(data: bytes) -> "str | None":
    """The image type named by the file's magic bytes, or None if it is not one of the four allowed kinds."""
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


class BlobError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


class BlobStore:
    def __init__(self, root: Path):
        self.root = Path(root)   # created (owner-only) with the first picture

    def _find(self, blob_id: str) -> "tuple[Path, str] | None":
        if not isinstance(blob_id, str) or not BLOB_ID_RE.match(blob_id):
            return None
        for ext, mime in TYPES.items():
            p = self.root / f"{blob_id}.{ext}"
            if p.is_file():
                return p, mime
        return None

    def exists(self, blob_id: str) -> bool:
        return self._find(blob_id) is not None

    def put(self, data: bytes) -> dict:
        """Store the bytes. Returns {id, size, type}. The same bytes always give the same id."""
        if not data:
            raise BlobError(400, "The image is empty")
        if len(data) > MAX_BLOB:
            raise BlobError(413, f"Images can be at most {MAX_BLOB // (1024 * 1024)} MB")
        mime = sniff(data)
        if mime is None:
            raise BlobError(415, "Only JPEG, PNG, WebP and GIF images are accepted")
        blob_id = hashlib.sha256(data).hexdigest()
        if not self.root.is_dir():
            self.root.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(self.root, 0o700)
            except OSError:
                pass
        path = self.root / f"{blob_id}.{EXT_OF[mime]}"
        if not path.exists():
            tmp = self.root / f"{blob_id}.tmp"
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        return {"id": blob_id, "size": len(data), "type": mime}

    def get(self, blob_id: str) -> "tuple[bytes, str] | None":
        hit = self._find(blob_id)
        if hit is None:
            return None
        try:
            data = hit[0].read_bytes()
        except OSError:
            return None
        mime = sniff(data)   # served with the type of the bytes, not of the file name
        return (data, mime) if mime else None

    def delete(self, blob_id: str) -> bool:
        """Remove one stored image. Returns False if there is no such image. The caller decides whether it is still in use."""
        hit = self._find(blob_id)
        if hit is None:
            return False
        try:
            hit[0].unlink()
        except FileNotFoundError:
            return False
        return True
