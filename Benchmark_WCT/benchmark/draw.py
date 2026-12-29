#!/usr/bin/env python3
"""The draw of an exam: half of its starts come from a public lottery, after the entry was handed in, so that nobody can know or choose them.

    python benchmark/draw.py 28                      the draw for pull request 28: the first after it was opened
    python benchmark/draw.py --after now             the first from now on; or --after 2027-01-03T12:00:00Z
    python benchmark/draw.py --round 6770999         one of them
    python benchmark/draw.py --check 6770999:5c12...      whether the lottery said so (with 28 before it: and whether it is the draw of that pull request)

It prints ROUND:VALUE, for `play.py --exam NAME --draw ROUND:VALUE` (scoring.drawn makes eight starts of it).  The records keep it, and what
the lottery said is kept for good: anybody can check a draw years later.

The lottery is drand (https://drand.love), a beacon of random numbers that several organisations run together, among them Cloudflare, EPFL and Protocol
Labs.  Every 30 seconds it publishes 32 bytes that none of them could know before or choose.  This program needs a network, the games need none.  Standard library only."""
import argparse
import hashlib
import json
import math
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone

CHAIN = "8990e7a9aaed2ffed73dbd7092123d6f289930540d7651336225dc172e51b2ce"      # the beacon's first and longest chain
GENESIS, PERIOD = 1595431050, 30                             # seconds since 1970 of its first round; seconds between two rounds
SPEAKERS = ("https://api.drand.sh", "https://drand.cloudflare.com", "https://api2.drand.sh")
PULLS = "https://api.github.com/repos/Frank-ZY-Dou/Dynamics-Modeling/pulls/{0}"


def time_of(number):
    """When a round is drawn, in seconds since 1970."""
    return GENESIS + (number - 1) * PERIOD


def after(moment):
    """The first round that is drawn after a moment."""
    return math.floor((moment - GENESIS) / PERIOD) + 2


def said(moment):
    return f"{datetime.fromtimestamp(moment, timezone.utc):%Y-%m-%d %H:%M:%S} UTC"


def fetched(address):
    with urllib.request.urlopen(urllib.request.Request(address, headers={"User-Agent": "RobotWCT"}), timeout=20) as answer:
        return json.load(answer)


def value(number):
    """What the beacon said in a round, 64 hexadecimal digits; if it is still to come, it is waited for."""
    wait = time_of(number) + 3 - time.time()
    if wait > 0:
        print(f"round {number} is drawn at {said(time_of(number))}: waiting", file=sys.stderr, flush=True)
        time.sleep(wait)
    trouble = []
    for speaker in SPEAKERS:
        try:
            told = fetched(f"{speaker}/{CHAIN}/public/{number}")
            if told["round"] == number and hashlib.sha256(bytes.fromhex(told["signature"])).hexdigest() == told["randomness"]:
                return told["randomness"]
            trouble.append(f"{speaker} answers for another round")
        except (OSError, ValueError, KeyError) as error:
            trouble.append(f"{speaker}: {error}")
    raise SystemExit("the beacon cannot be asked: " + "; ".join(trouble))


def opened(pull):
    """When a pull request was opened, as GitHub says."""
    return datetime.fromisoformat(fetched(PULLS.format(pull))["created_at"].replace("Z", "+00:00")).timestamp()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__.split("\n", 2)[2], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pull", type=int, nargs="?", help="the number of your pull request")
    parser.add_argument("--after", metavar="TIME", help="now, or a time with its zone, as 2027-01-03T12:00:00Z")
    parser.add_argument("--round", type=int)
    parser.add_argument("--check", metavar="ROUND:VALUE")
    args = parser.parse_args()
    if args.check:
        if not re.fullmatch(r"\d+:[0-9a-f]{64}", args.check):
            parser.error("--check ROUND:VALUE, the value with 64 hexadecimal digits")
        number, given = args.check.split(":")
        wrong = [] if value(int(number)) == given else ["the beacon said something else in this round"]
        if args.pull and int(number) != after(opened(args.pull)):
            wrong.append(f"the first round after pull request {args.pull} was opened is {after(opened(args.pull))}")
        print("; ".join(wrong) or f"right: round {number}, drawn at {said(time_of(int(number)))}")
        return 1 if wrong else 0
    if [args.pull, args.after, args.round].count(None) != 2:
        parser.error("give the number of a pull request, or --after TIME, or --round NUMBER")
    if args.round is not None:
        number = args.round
    elif args.after == "now":
        number = after(time.time())
    else:
        moment = opened(args.pull) if args.after is None else datetime.fromisoformat(args.after.replace("Z", "+00:00"))
        if args.after is not None:
            if moment.tzinfo is None:
                parser.error("--after: a time with its zone, as 2027-01-03T12:00:00Z")
            moment = moment.timestamp()
        number = after(moment)
        print(f"round {number}, drawn at {said(time_of(number))}, is the first after {said(moment)}", file=sys.stderr)
    print(f"{number}:{value(number)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
