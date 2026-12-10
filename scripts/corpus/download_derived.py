"""Downloads every output of the pipeline (data/derived/, 750 MB unpacked)
from the project's Google Drive, so the pipeline can be rerun without the
Wikipedia dump.

The archive also holds what the pipeline takes from the dump: article text
(text/), link graphs (links/{corpus}.edges.tsv) and the title map that
split_link_sources.py --cached-titles reads (links/resolvable_titles.tsv).

  python scripts/corpus/download_derived.py           # refuses to overwrite data/derived/
  python scripts/corpus/download_derived.py --force   # unpacks over it
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import urllib.request
from pathlib import Path

FILE_ID = "1zZAZVdGUaLbPZKH-IU-03ufrsMYVNj9O"
SHA256 = "649f4b01a09c717be18282968577e662f6ad2f452c70902439fd2896a4fd1741"
URL = f"https://drive.usercontent.google.com/download?id={FILE_ID}&export=download&confirm=t"

DATA = Path(__file__).resolve().parents[2] / "data"
ARCHIVE = DATA / "derived.tar.xz"


def download(path: Path) -> None:
    part = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(URL, timeout=60) as r:
        if "text/html" in r.headers.get("Content-Type", ""):
            sys.exit("Drive returned a web page instead of the archive; "
                     f"download it by hand from https://drive.google.com/file/d/{FILE_ID} to {path}")
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        with open(part, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)
    print()
    part.rename(path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="unpack even if data/derived/ already has files")
    ap.add_argument("--keep", action="store_true", help="keep data/derived.tar.xz after unpacking")
    args = ap.parse_args()

    target = DATA / "derived"
    if target.exists() and any(target.iterdir()) and not args.force:
        sys.exit(f"{target} already has files; rerun with --force to unpack over them")

    if ARCHIVE.exists():
        print(f"using {ARCHIVE}")
    else:
        print(f"downloading {ARCHIVE.name} (267 MB)")
        download(ARCHIVE)
    if sha256(ARCHIVE) != SHA256:
        sys.exit(f"{ARCHIVE} does not match the expected checksum; delete it and rerun")

    print(f"unpacking into {target}")
    with tarfile.open(ARCHIVE, "r:xz") as tar:
        tar.extractall(DATA, filter="data")
    if not args.keep:
        ARCHIVE.unlink()
    print("done")


if __name__ == "__main__":
    main()
