#!/usr/bin/env python3
"""Fetch the Super Visual Mimic (SVM) policy, its robot model and its source, pinned and checked.

Runs with Python 3.11+ and git; standard library only.  Safe to run again: a file that is
present and has the right content is kept, anything else is fetched anew.

Into third_party/svm/:
  download/   the files as published in web_demo/ of github.com/SuperVisualMimic/supervisualmimic.github.io
              at commit WEB_COMMIT, each checked against the git blob id of that commit
  assets/     the same files, unzipped: policy.onnx, model.mjb, meta.json, courses.json, parity.json, robot.bin
  source/     the training repository github.com/SuperVisualMimic/SuperVisualMimic at SOURCE_COMMIT
  receipt.tsv path, bytes, sha256 and source of every file in assets/

Licence: both the training repository and web_demo/ carry the Apache License 2.0 (checked 2026-12-20).
"""
import gzip
import hashlib
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

DEST = Path(__file__).resolve().parent.parent.parent / "third_party" / "svm"
WEB_COMMIT = "1cbf225c4d8a74e3b1db5b44f413cc835413b9f7"
WEB_RAW = f"https://raw.githubusercontent.com/SuperVisualMimic/supervisualmimic.github.io/{WEB_COMMIT}/web_demo/"
SOURCE_URL = "https://github.com/SuperVisualMimic/SuperVisualMimic"
SOURCE_COMMIT = "6db2a228973fe1f2b6962bb3fbda704062ad55df"
# path below web_demo/, git blob id, bytes, name in assets/
FILES = (
    ("LICENSE", "d645695673349e3947e8e5ae42332d0ac3164cd7", 11358, "LICENSE"),
    ("assets/meta.json", "4a57f303684b4e46eba27816e7cd7b669fbcf969", 43310, "meta.json"),
    ("assets/parity.json", "f1a6cca64588f7fc05bef9b293496fbd244f9894", 1218538, "parity.json"),
    ("assets/courses.json.gz", "f3b08242c15440ccae3bf94dc4ea4d766ca6adc8", 716379, "courses.json"),
    ("assets/model.mjb.gz", "085418d45399f1b5ef267809cfa9b3b1bd060cde", 14001, "model.mjb"),
    ("assets/robot.bin.gz", "b7878d2093bdf4b31a347399bc966d26b46719bf", 1647373, "robot.bin"),
    ("assets/policy.f32.onnx.gz", "c2279b40e3fa791eb20a2eae9d3bad7bafa949d0", 38896511, "policy.onnx"),
)
MIN_FREE_BYTES = 5 * 1024 ** 3


def blob_id(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def write(path, data):
    """Put `data` at `path` in one move, and leave a file that already holds it alone: other jobs may be reading."""
    if path.exists() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.uname().nodename}.{os.getpid()}.part")
    part.write_bytes(data)
    part.replace(path)


def fetch(rel, blob, size):
    """The published bytes of one file, from disk when they are already right."""
    path = DEST / "download" / rel
    if path.exists():
        data = path.read_bytes()
        if blob_id(data) == blob:
            print(f"KEEP  {rel}")
            return data
        print(f"STALE {rel}: content differs from the pinned commit, fetching it again")
    request = urllib.request.Request(WEB_RAW + rel, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=300) as response:
        data = response.read()
    if len(data) != size or blob_id(data) != blob:
        raise RuntimeError(f"{rel}: got {len(data)} bytes, blob {blob_id(data)}; expected {size}, {blob}")
    write(path, data)
    print(f"GOT   {rel} ({size} bytes, blob id matches)")
    return data


def fetch_source():
    """The training repository at the pinned commit, without its history."""
    target = DEST / "source"
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1")

    def git(*args, cwd):
        return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, timeout=900, capture_output=True,
                              text=True).stdout.strip()

    if target.exists():
        if git("rev-parse", "HEAD", cwd=target) == SOURCE_COMMIT:
            print("KEEP  source")
            return
        raise RuntimeError(f"{target} exists but is not at {SOURCE_COMMIT}; remove it by hand")
    part = DEST / "source.part"
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    git("init", "-q", cwd=part)
    git("fetch", "-q", "--depth", "1", SOURCE_URL, SOURCE_COMMIT, cwd=part)
    git("checkout", "-q", "FETCH_HEAD", cwd=part)
    got = git("rev-parse", "HEAD", cwd=part)
    if got != SOURCE_COMMIT:
        raise RuntimeError(f"source: checked out {got}, expected {SOURCE_COMMIT}")
    part.rename(target)
    print(f"GOT   source at {SOURCE_COMMIT}")


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(DEST).free
    print(f"free space at {DEST}: {free / 1024 ** 3:.0f} GB")
    if free < MIN_FREE_BYTES:
        print("== FETCH: FAIL (not enough free space)")
        return 1
    rows = []
    try:
        for rel, blob, size, name in FILES:
            data = fetch(rel, blob, size)
            if rel.endswith(".gz"):
                data = gzip.decompress(data)
            write(DEST / "assets" / name, data)
            rows.append((f"assets/{name}", len(data), hashlib.sha256(data).hexdigest(), WEB_RAW + rel))
        fetch_source()
    except Exception as exc:
        print(f"== FETCH: FAIL ({exc!r})")
        return 1
    lines = [f"# {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; web_demo at {WEB_COMMIT}; "
             f"source {SOURCE_URL} at {SOURCE_COMMIT}", "path\tbytes\tsha256\tsource"]
    lines += ["\t".join(map(str, row)) for row in rows]
    write(DEST / "receipt.tsv", ("\n".join(lines) + "\n").encode())
    for row in rows:
        print(f"      {row[0]:<22} {row[1]:>10}  {row[2]}")
    print("== FETCH: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
