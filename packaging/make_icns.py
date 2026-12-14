"""Write an .icns file from the brand app-icon PNGs (standard library only)."""
import struct
import sys
from pathlib import Path

# icns chunk types that hold PNG data: ic09 = 512 px, ic10 = 1024 px
SIZES = [("ic09", "app-icon-512.png"), ("ic10", "app-icon-1024.png")]


def build(src: Path, out: Path) -> None:
    chunks = b""
    for kind, name in SIZES:
        data = (src / name).read_bytes()
        chunks += kind.encode() + struct.pack(">I", len(data) + 8) + data
    out.write_bytes(b"icns" + struct.pack(">I", len(chunks) + 8) + chunks)


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
