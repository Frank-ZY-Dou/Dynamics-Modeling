#!/usr/bin/env python3
"""A person as the brain: you point at the floor, the robot goes there.

    python examples/human_brain.py                              # opens http://127.0.0.1:8765

You play the same 16 games against the fixed rules as every other brain: 8 starts, once as chaser and once as evader.
You see what a language model is told, drawn instead of written: the map, where both robots are, where they are heading,
how fast they are, their ways, and the time left.  Left out are the heights of the structures and the list of crossings:
the robot chooses those by itself.  The page asks for your name and lets you practise first, from starts 5000 and on;
games of practice are not kept, and at the end the page says which starts they were, for the pull request.

  click, or hold and drag   the robot makes for that point, by itself and round the structures, until you point elsewhere
  arrow keys                move that point by half a metre
  S                         the robot stands still
  space                     stops and starts the game.  The world waits for you as long as you like, as it does for the models
  1, 2, 3                   a quarter, half (at first) or all of the speed of life, if the computer keeps up

The games go to records/YOUR_NAME_vs_rules, in the format of every other brain's.  Standard library only; the server
answers to this computer alone.  On a remote machine: ssh -L 8765:127.0.0.1:8765 THAT_MACHINE, then open the address here.
The page takes its typeface from Google Fonts, as the project page does; without a network it uses one of the computer's.

The page is human_brain.html.  Opened by itself, without this program, it is a demonstration: the same arena and the same
controls, with a simple model of motion in place of the simulation.  Nothing played there counts.
"""
import argparse
import json
import os
import platform
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = Path(__file__).resolve().with_name("human_brain.html")
HALF_SECOND = 0.5
PACES = (0.25, 0.5, 1.0)
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,30}")              # as benchmark/play.py takes them
TAKEN = ("rules", "search", "still", "wander", "echo", "person", "seeker")


class Stopped(Exception):
    """The person ended the practice."""


def map_of(text):
    """The map of the arena, which stands as a JSON object in the rules that every brain gets."""
    at = text.rfind('{"area"')
    if at < 0:
        raise ValueError("no map in the rules")
    return json.JSONDecoder().raw_decode(text[at:])[0]


class Table:
    """What the page and the game exchange: the newest observation one way, the point where to go the other way.

    phase: welcome (the page asks for a name), practice, ready (between the practice and the games that count), exam, done
    or failed.  version grows with every change, so that the page can wait for the next one."""

    def __init__(self, pace, name, practice, exam, folder):
        self.lock = threading.Condition()
        self.folder, self.name, self.can_practise, self.exam = folder, name, practice, exam
        self.phase, self.version, self.wish, self.summary, self.error = "welcome", 0, None, None, None
        self.pace, self.running, self.goal, self.sent = pace, False, None, 0.0
        self.turn, self.number, self.map, self.trail, self.last, self.round = None, 0, None, [], None, 0
        self.games, self.results, self.begun, self.practised, self.recordable = 0, [], 0, None, recordable()

    def changed(self):
        """To be called with the lock held."""
        self.version += 1
        self.lock.notify_all()

    def begin(self, phase, games):
        with self.lock:
            self.phase, self.games, self.results, self.wish, self.last = phase, games, [], None, None
            self.turn, self.goal, self.running, self.trail = None, None, False, []
            self.round, self.begun = self.round + 1, 0
            self.changed()

    def ask(self, turn):
        """A turn of the game: waits for the person, and for the clock of the page, and returns the answer."""
        seen = json.loads(turn["messages"][-1]["content"])
        with self.lock:
            here = self.round
            if seen["time"] < 0.01:                              # a new game: it stands until the person starts it
                self.map = map_of(turn["system"])
                self.goal, self.running, self.trail, self.last, self.begun = None, False, [], None, self.begun + 1
            self.turn, self.number = seen, self.number + 1
            self.trail.append([seen["me"]["x"], seen["me"]["y"], seen["other"]["x"], seen["other"]["y"]])
            self.changed()
            while not (self.running and time.monotonic() - self.sent >= HALF_SECOND / self.pace):
                if self.round != here or self.wish == "stop":
                    return {"stand": True}
                self.lock.wait(0.02 if self.running else 0.5)
            self.sent = time.monotonic()
            return {"stand": True} if self.goal is None else {"go": self.goal}

    def told(self, news):
        """What the person did: a click, a key, a button.  Returns what is wrong with it, if anything."""
        with self.lock:
            playing = self.turn is not None and self.last is None and self.phase in ("practice", "exam")
            if "go" in news and playing:
                self.goal, self.running = [round(float(v), 2) for v in news["go"]], True
            if news.get("stand") and playing:
                self.goal, self.running = None, True
            if "run" in news and playing:
                self.running = bool(news["run"])
            if news.get("pace") in PACES:
                self.pace = news["pace"]
            if news.get("stop") and self.phase == "practice":
                self.wish = "stop"
            if news.get("begin") in ("practice", "exam") and self.phase in ("welcome", "ready"):
                name = str(news.get("name") or self.name or "").strip()
                wrong = self.wrong(name)
                if wrong:
                    return wrong
                self.name, self.wish = name, news["begin"]
            self.changed()
        return None

    def wrong(self, name):
        if not NAME.fullmatch(name):
            return "Letters, digits and hyphens, please, 31 at most."
        if name.lower() in TAKEN:
            return f"The name {name} belongs to one of the benchmark's own players."
        folder = self.folder(name)
        if folder.exists() and any(folder.iterdir()):
            played = sum('"summary"' in f.read_text() for f in folder.glob("g*.result.json"))
            if played < self.exam:
                return (f"An unfinished run of {name} is there ({played} of {self.exam} games), and it cannot be continued. Move {shown(folder)} "
                        "aside, keep it, start again, and mention it when you send in your games.")
            return (f"There are games of {name} already, and the first complete run is the entry. To play again, move {shown(folder)} aside, "
                    "keep it, and say in the pull request that you played more than once.")
        return None

    def wait_for_wish(self):
        with self.lock:
            while self.wish not in ("practice", "exam"):
                self.lock.wait(0.5)
            return self.wish

    def state(self, seen=-1, patience=10.0):
        """The state of play, once it is another than version `seen`, or after `patience` seconds."""
        until = time.monotonic() + patience
        with self.lock:
            while self.version == seen and time.monotonic() < until:
                self.lock.wait(until - time.monotonic())
            return {"version": self.version, "phase": self.phase, "name": self.name, "practice": self.can_practise, "exam": self.exam, "turn": self.turn,
                    "number": self.number, "map": self.map, "trail": self.trail, "goal": self.goal, "running": self.running,
                    "pace": self.pace, "games": self.games, "results": self.results, "last": self.last, "summary": self.summary,
                    "error": self.error, "recordable": self.recordable}


def recordable():
    """Whether games recorded here can be checked by others: CONTRIBUTING.md, Set up."""
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        return False
    try:
        return "avx512" not in Path("/proc/cpuinfo").read_text()
    except OSError:
        return False


def server(table, port):
    page = PAGE.read_text(encoding="utf-8").replace('data-mode="demo"', 'data-mode="live"', 1)
    local = re.compile(r"(127\.0\.0\.1|localhost)(:\d+)?")    # another site open in the same browser has no say here

    class Page(BaseHTTPRequestHandler):
        def reply(self, body, kind="application/json"):
            body = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def stranger(self):
            host, origin = self.headers.get("Host", ""), self.headers.get("Origin")
            return not local.fullmatch(host) or origin not in (None, "http://" + host)

        def do_GET(self):
            if self.stranger():
                return self.send_error(403)
            path, _, seen = self.path.partition("?seen=")
            if path == "/state":
                self.reply(json.dumps(table.state(int(seen) if re.fullmatch(r"-?\d+", seen) else -1)))
            elif path == "/":
                self.reply(page, "text/html; charset=utf-8")
            else:
                self.send_error(404)

        def do_POST(self):
            if self.stranger():
                return self.send_error(403)
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/turn":
                self.reply(json.dumps(table.ask(data)))
            elif self.path == "/told":
                self.reply(json.dumps({"wrong": table.told(data)}))
            else:
                self.send_error(404)

        def handle(self):
            try:
                super().handle()
            except (BrokenPipeError, ConnectionResetError):      # the page was closed or loaded again
                pass

        def log_message(self, *_):
            pass

    made = ThreadingHTTPServer(("127.0.0.1", port), Page)
    made.daemon_threads = True
    threading.Thread(target=made.serve_forever, daemon=True).start()
    return made


def seat(address):
    """The player program that a game starts: it carries every turn to the page's server and brings the answer back."""
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))      # a proxy has no way to this computer's own address
    for line in sys.stdin:
        request = urllib.request.Request(address + "/turn", line.encode(), {"Content-Type": "application/json"})
        with direct.open(request, timeout=None) as answer:
            print(json.dumps({"reply": answer.read().decode()}), flush=True)


def told_by(result, name):
    """A finished game as the page shows it: the role of `name`, how it ended, the seconds that the evader stayed free, and
    where both robots were at the end."""
    s, brains = result["summary"], result.get("brain", result)
    role, how, seconds = "chaser" if brains["chaser"] == name else "evader", s["outcome"], float(s["seconds"])
    ends = s.get("ends") or {}
    me, other = ends.get(role), ends.get("evader" if role == "chaser" else "chaser")
    return {"role": role, "how": how, "seconds": seconds, "free": 30.0 if how in ("evaded", "chaser fell") else seconds,
            "ends": [me[:2], other[:2]] if me and other else None}


def margin(rows):
    """(seconds needed as chaser, seconds free as evader, how much longer free than the opponent) over finished games."""
    mean = {role: sum(r["free"] for r in rows if r["role"] == role) / max(1, sum(r["role"] == role for r in rows)) for role in ("chaser", "evader")}
    return round(mean["chaser"], 1), round(mean["evader"], 1), round(mean["evader"] - mean["chaser"], 1)


def others():
    """What the brains of the leaderboard reached in the same 16 games: [name, code, margin], best first."""
    found = []
    try:
        board = json.loads((ROOT / "leaderboard.json").read_text())
        for entry in board["reference"]:
            files = sorted((ROOT / entry["records"]).glob("g*.result.json"))
            if entry.get("track") != "global" or entry.get("arena") != "quad12" or entry["cerebellum"] != "wct_moves_robust_s2" or len(files) != 16:
                continue
            brain = board["brains"][entry["brain"]]
            found.append([brain["name"], brain.get("card", {}).get("code", ""), margin([told_by(json.loads(f.read_text()), entry["brain"]) for f in files])[2]])
    except (OSError, KeyError, ValueError):                      # a checkout without the records: the page leaves the comparison out
        return []
    return sorted(found, key=lambda one: -one[2])


def shown(folder):
    """A folder as it is typed in this one."""
    try:
        return folder.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(folder.resolve())


def play(table, name, out, seeds, first, address, extra):
    """One call of benchmark/play.py, one game at a time, with the page as one of the two brains."""
    seen, me = set(), f"{shlex.quote(sys.executable)} {shlex.quote(str(Path(__file__).resolve()))} --seat {address}"
    rows, log = [], tempfile.TemporaryFile("w+")
    game = subprocess.Popen([sys.executable, str(ROOT / "benchmark/play.py"), "--match", f"{name},rules", "--player", f"{name}=command:{me}",
                             "--seeds", str(seeds), "--from-seed", str(first), "--workers", "1", "--out", str(out), *extra],
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        while True:
            ended, begun = game.poll() is not None, table.begun     # both read before the folder is
            for f in sorted(Path(out).glob("g*.result.json")):
                if f.name in seen:
                    continue
                try:
                    result = json.loads(f.read_text())
                except ValueError:                               # it is being written
                    continue
                seen.add(f.name)
                if "summary" not in result:                      # the run is lost: better now than after the last game
                    raise RuntimeError(f"{result.get('label', f.name)} failed:\n{str(result.get('error', ''))[-1500:]}")
                rows.append(told_by(result, name))
                with table.lock:
                    table.results, table.last, table.running = list(rows), rows[-1], False
                    table.changed()
            if begun - 1 > len(rows):
                raise RuntimeError(f"game {len(rows) + 1} ended without a result: its process was killed")
            if ended:
                break
            if table.wish == "stop":
                raise Stopped
            time.sleep(0.1)
        if game.returncode or len(rows) != 2 * seeds:
            log.seek(0)
            raise RuntimeError(f"benchmark/play.py ended with {game.returncode} after {len(rows)} of {2 * seeds} games:\n{log.read()[-1500:]}")
        return rows
    finally:
        try:
            os.killpg(game.pid, signal.SIGTERM)                  # with the processes of its games
        except (ProcessLookupError, PermissionError):            # they have ended
            pass
        game.wait()
        log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", help="your name on the board: letters, digits and hyphens (default: the page asks)")
    parser.add_argument("--seeds", type=int, default=8, help="starts, each in both roles (default 8, the exam of every brain)")
    parser.add_argument("--from-seed", type=int, default=0, help="the first start (default 0; from 1000 on the evader starts anywhere)")
    parser.add_argument("--practice", type=int, default=2, help="starts of a round of practice, each in both roles (default 2; 0: none)")
    parser.add_argument("--out", type=Path, help="folder of the games (default records/NAME_vs_rules)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--pace", type=float, default=0.5, choices=PACES, help="speed of the game at first: 1 is the speed of life (default 0.5)")
    parser.add_argument("--no-browser", action="store_true", help="only say where the page is")
    for option in ("--assets", "--arena", "--policy", "--moves", "--doors"):
        parser.add_argument(option, help="as benchmark/play.py takes it")
    parser.add_argument("--clock", help=argparse.SUPPRESS)
    parser.add_argument("--seat", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.seat:
        return seat(args.seat)
    if args.clock is not None:
        parser.error("the thinking clock counts tokens, and a person writes none: play in the world that waits")
    if args.seeds < 1 or args.practice < 0:
        parser.error("--seeds must be at least 1, and --practice not negative")
    given = {o: getattr(args, o) for o in ("assets", "arena", "policy", "moves", "doors") if getattr(args, o) is not None}
    extra = [word for option, value in given.items() for word in (f"--{option}", value)]

    def end(*_):                                                 # the terminal was closed: the games end with this program
        raise KeyboardInterrupt
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name) and signal.getsignal(getattr(signal, name)) != signal.SIG_IGN:
            signal.signal(getattr(signal, name), end)
    folder = lambda name: args.out or ROOT / "records" / f"{name}_vs_rules"
    table, address = Table(args.pace, args.name, args.practice > 0, 2 * args.seeds, folder), f"http://127.0.0.1:{args.port}"
    if args.name and table.wrong(args.name):
        parser.error(table.wrong(args.name))
    try:
        server(table, args.port)
    except OSError as error:
        parser.error(f"port {args.port} cannot be used ({error.strerror}): is the program running already? Otherwise give another one with --port")
    if not table.recordable:
        print("Games recorded on this computer cannot be checked by others: that takes x86-64 Linux without AVX-512 (CONTRIBUTING.md, Set up).")
    print(f"Open {address} in a browser. It is your turn there.", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    first = 5000                                                 # the starts of the practice: never those of the exam
    try:
        while table.wait_for_wish() == "practice":
            table.begin("practice", 2 * args.practice)
            table.practised = [5000, first + args.practice - 1]
            with tempfile.TemporaryDirectory() as d:
                try:
                    play(table, table.name, Path(d) / "practice", args.practice, first, address, extra)
                    time.sleep(3.0)                              # the end of the last game stays in sight
                except Stopped:
                    pass
            first += args.practice
            table.begin("ready", 0)
        out = folder(table.name)
        table.begin("exam", 2 * args.seeds)
        rows = play(table, table.name, out, args.seeds, args.from_seed, address, extra)
    except RuntimeError as error:
        print(error, file=sys.stderr, flush=True)
        with table.lock:
            table.phase, table.error = "failed", str(error)
            table.changed()
        return stay(1)
    chase, free, longer = margin(rows)
    same = (args.seeds, args.from_seed) == (8, 0) and not set(given) - {"assets"}
    with table.lock:
        table.summary = {"chase": chase, "free": free, "margin": longer, "folder": shown(out), "quoted": shlex.quote(shown(out)),
                         "practised": table.practised, "others": others() if same else []}
        table.changed()
    print(f"{len(rows)} games in {out}\nas chaser you needed {chase:.1f} s, as evader you stayed free {free:.1f} s: "
          f"{longer:+.1f} s against the fixed rules", flush=True)
    time.sleep(3.0)                                              # the end of the last game stays in sight
    with table.lock:
        table.phase = "done"
        table.changed()
    return stay(0)


def stay(status):
    """The last page can be read, and loaded again, until the person ends the program."""
    print("The page stays open. Press Ctrl-C to end.", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        return status


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        raise SystemExit("\nstopped")
