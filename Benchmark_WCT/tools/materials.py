#!/usr/bin/env python3
"""The list of materials: docs/MATERIALS.md from docs/materials.json.

    python tools/materials.py             # writes docs/MATERIALS.md
    python tools/materials.py --check     # exit 1 if something is missing, or if the page is not what the list gives

A material is a video, a picture, a drawing, a page or a document by somebody else from which a part of this benchmark was
made.  An entry of docs/materials.json says

    what        video, picture, drawing, page, document or model
    title       as it stands there
    whose       who published it, as named there: whom to ask for permission
    link        the place where the owner shows it, not a copy
    published   YYYY-MM-DD, if it is known
    read        what was taken from it: the seconds of a video, the page of a document
    used        the arenas (their names in play.py) or parts it was used for
    seen        YYYY-MM-DD, when it was last looked at
    by          who brought it, if that was not the maker of the benchmark

The check also reads the arena files: every link that one of them names as a source must be on the list, and every arena of
play.py must have a material.  Standard library only."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIST, PAGE = ROOT / "docs" / "materials.json", ROOT / "docs" / "MATERIALS.md"
MUST, MAY = ("what", "title", "whose", "link", "read", "used", "seen"), ("published", "by")
KINDS = ("video", "picture", "drawing", "page", "document", "model")
VIDEO = re.compile(r"(?:youtu\.be/|youtube\.com/watch\?v=)([\w-]{11})")
HEAD = """# Materials

[RobotWCT](../README.md) &nbsp;·&nbsp; [Arenas](ARENAS.md) &nbsp;·&nbsp; [References](REFERENCES.md) &nbsp;·&nbsp; [Contributing](../CONTRIBUTING.md)

Every video, drawing, page and document by somebody else from which a part of this benchmark was made: whose it is, where it is, and what was
read from it. The materials belong to their owners and are not in this folder; here is only what was read from them. For code, weights and
motion data see [`NOTICE`](../NOTICE).
"""
FOOT = """
## Add yours

Whoever brings an arena lists its materials in the same pull request:

1. Write one entry for each in [`materials.json`](materials.json): `what`, `title`, `whose`, `link`, `read`, `used`, `seen`, and `published` if it is known.
   `link` is the place where the owner shows it, not a copy of it. `read` names the seconds of a video or the page of a document.
2. Run `python tools/materials.py`. It writes this page. `bash tools/check.sh` fails if a source that an arena file names is missing here.
3. Leave the material itself out of the pull request (no frames, clips or drawings), unless its licence allows it. Then say which licence that is.
4. If the owner gave you a permission, say in the pull request what it covers.
"""


def key(link):
    """What tells one address from another: the video's id, or the address without its beginning and end."""
    video = VIDEO.search(link)
    return video.group(1) if video else re.sub(r"^https?://(www\.)?", "", link).rstrip("/").split("%20")[0]


def faults(entries):
    found = []
    for i, e in enumerate(entries):
        name = e.get("title", f"entry {i + 1}")
        found += [f"{name}: no {k}" for k in MUST if not e.get(k)] + [f"{name}: what is {k}?" for k in e if k not in MUST + MAY]
        if e.get("what") not in KINDS:
            found.append(f"{name}: what is one of {', '.join(KINDS)}")
        if not str(e.get("link", "")).startswith("https://"):
            found.append(f"{name}: the link begins with https://")
        found += [f"{name}: {k} is a day, YYYY-MM-DD" for k in ("seen",) if not re.fullmatch(r"\d{4}-\d\d-\d\d", str(e.get(k, "")))]
    keys = [key(e["link"]) for e in entries if e.get("link")]
    found += [f"twice on the list: {k}" for k in sorted({k for k in keys if keys.count(k) > 1})]
    for path in [*sorted((ROOT / "arena").glob("make_*.py")), *sorted((ROOT / "arena").glob("*.xml")), *sorted((ROOT / "arena" / "measure").glob("*_readings.py"))]:
        found += [f"{path.relative_to(ROOT)} names the video {v}, which is not on the list" for v in sorted(set(VIDEO.findall(path.read_text()))) if v not in keys]
    arenas = re.search(r"^ARENAS = \{(.*?)\}", (ROOT / "benchmark" / "play.py").read_text(), re.S | re.M).group(1)
    used = {u for e in entries for u in e.get("used", [])}
    found += [f"the arena {a} has no material on the list" for a in re.findall(r'"(\w+)":', arenas) if a not in used and a != "quad"]
    return found


def page(entries):
    lines, owners = [HEAD], {}
    for e in entries:
        owners.setdefault(e["whose"], []).append(e)
    for owner, some in sorted(owners.items(), key=lambda x: (-len(x[1]), x[0])):
        lines += [f"## {owner}", "", "| material | what was read | used for |", "|---|---|---|"]
        for e in sorted(some, key=lambda e: (KINDS.index(e["what"]), str(e.get("published", "")), e["title"])):
            day = f", {e['published']}" if e.get("published") else ""
            lines.append(f"| [{e['title'].replace('[', '(').replace(']', ')').replace('|', '/')}]({e['link']}) ({e['what']}{day}) | {e['read']} | {', '.join(f'`{u}`' if ' ' not in u else u for u in e['used'])} |")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n" + FOOT


def main():
    entries = json.loads(LIST.read_text())
    found = faults(entries)
    if not found and "--check" not in sys.argv:
        PAGE.write_text(page(entries))
    if not found and (not PAGE.exists() or PAGE.read_text() != page(entries)):
        found = ["docs/MATERIALS.md is not what docs/materials.json gives: run python tools/materials.py"]
    print("\n".join(found) if found else f"{len(entries)} materials of {len({e['whose'] for e in entries})} owners")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
