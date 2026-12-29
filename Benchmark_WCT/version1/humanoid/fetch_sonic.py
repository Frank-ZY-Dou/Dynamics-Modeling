#!/usr/bin/env python3
"""Fetch the three networks of SONIC (865 MB), pinned and checked: python humanoid/fetch_sonic.py [FOLDER]

They come from https://huggingface.co/nvidia/GEAR-SONIC at REVISION into third_party/sonic/ (or FOLDER; humanoid/guests.py looks where SONIC_FILES says, else there).  They are too large for this
folder and carry NVIDIA's Open Model License (policies/sonic/LICENSE).  Standard library only.  Safe to run again: a file that is there and right is kept."""
import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path

REVISION = "6733128a3d8a523b1418b06bca3cdf61c8b0987f"
FROM = f"https://huggingface.co/nvidia/GEAR-SONIC/resolve/{REVISION}/"
FILES = (("model_decoder.onnx", 40900688, "c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed"),
         ("model_encoder.onnx", 50100513, "013ab0287236aa2721e13f1e936d699db982302d0de0bfcdae76d5c3245362d3"),
         ("planner_sonic.onnx", 773952989, "39b553e197f62f077975ba38512bc04781a3fc37c2af7c6756e04629f760edea"))


def right(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == digest


def main():
    to = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent.parent / "third_party" / "sonic"
    to.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(to).free < 3 * 1024 ** 3:
        print("== FETCH: FAIL (less than 3 GB free)")
        return 1
    for name, size, digest in FILES:
        if right(to / name, size, digest):
            print(f"KEEP  {name}")
            continue
        part = to / f"{name}.{os.getpid()}.part"
        request = urllib.request.Request(FROM + name, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(request, timeout=300) as response, open(part, "wb") as file:
            shutil.copyfileobj(response, file, 1 << 20)
        if not right(part, size, digest):
            part.unlink()
            print(f"== FETCH: FAIL ({name} is not the file of revision {REVISION[:7]})")
            return 1
        part.replace(to / name)
        print(f"GOT   {name} ({size:,} bytes, sha256 matches)")
    print("== FETCH: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
