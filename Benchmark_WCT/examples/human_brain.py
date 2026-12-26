#!/usr/bin/env python3
"""A person as the brain: you point at the map, the robot goes there.

    python examples/human_brain.py --name YOUR_NAME              # opens http://127.0.0.1:8765

You play the same 16 games against the fixed rules as every other brain: 8 starts, once as chaser and once as evader.
You see what a language model is told, drawn instead of written: the map, where both robots are, where they are heading,
how fast they are, and the time left.  Before them come four games to practise, from other starts; they are not kept.

  click          the robot makes for that point, by itself and round the structures, until you click elsewhere
  S              it stands still
  space          stops and starts the game.  The world waits for you as long as you like, as it does for the models
  + and -        faster and slower (at first the game runs at half the speed of life)

The games go to records/YOUR_NAME_vs_rules, in the format of every other brain's.  Standard library only; the page is
served to this computer alone.  On a remote machine: ssh -L 8765:127.0.0.1:8765 THAT_MACHINE, then open the address here.
"""
import argparse
import json
import re
import shlex
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HALF_SECOND = 0.5


def map_of(text):
    """The map of the arena, which stands as a JSON object in the rules that every brain gets."""
    at = text.rfind('{"area"')
    if at < 0:
        raise SystemExit("no map in the rules")
    return json.JSONDecoder().raw_decode(text[at:])[0]


class Table:
    """What the page and the game exchange: the newest observation one way, the point where to go the other way."""

    def __init__(self, pace):
        self.lock = threading.Condition()
        self.pace, self.running, self.goal, self.sent = pace, False, None, 0.0
        self.turn, self.number, self.map, self.trail = None, 0, None, []
        self.game, self.games, self.practice, self.note, self.over, self.summary = 0, 0, True, "", True, None

    def ask(self, turn):
        """A turn of the game: waits for the person, and for the clock of the page, and returns the answer."""
        seen = json.loads(turn["messages"][-1]["content"])
        with self.lock:
            if seen["time"] < 0.01:                              # a new game: it stands until the person starts it
                self.map = map_of(turn["system"])
                self.goal, self.running, self.trail, self.over, self.note = None, False, [], False, ""
                self.game += 1
            self.turn, self.number = seen, self.number + 1
            self.trail.append([seen["me"]["x"], seen["me"]["y"], seen["other"]["x"], seen["other"]["y"]])
            self.lock.notify_all()
            while not (self.running and time.monotonic() - self.sent >= HALF_SECOND / self.pace):
                self.lock.wait(0.02 if self.running else 0.5)
            self.sent = time.monotonic()
            return {"stand": True} if self.goal is None else {"go": self.goal}

    def told(self, news):
        """What the person did: a click, a key."""
        with self.lock:
            if "go" in news:
                self.goal, self.running = [round(float(v), 2) for v in news["go"]], True
            if news.get("stand"):
                self.goal, self.running = None, True
            if news.get("pause"):
                self.running = not self.running
            if "faster" in news:
                self.pace = min(4.0, max(0.125, self.pace * (2.0 if news["faster"] else 0.5)))
            self.lock.notify_all()

    def state(self):
        with self.lock:
            return {"turn": self.turn, "number": self.number, "map": self.map, "trail": self.trail[-240:], "goal": self.goal,
                    "running": self.running, "pace": self.pace, "game": self.game, "games": self.games, "over": self.over,
                    "practice": self.practice, "note": self.note, "summary": self.summary}


def server(table, port):
    class Page(BaseHTTPRequestHandler):
        def reply(self, body, kind="application/json"):
            body = body if isinstance(body, bytes) else body.encode()
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/state":
                self.reply(json.dumps(table.state()))
            elif self.path == "/":
                self.reply(PAGE, "text/html; charset=utf-8")
            else:
                self.send_error(404)

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/turn":
                self.reply(json.dumps(table.ask(data)))
            elif self.path == "/told":
                table.told(data)
                self.reply("{}")
            else:
                self.send_error(404)

        def log_message(self, *_):
            pass

    made = ThreadingHTTPServer(("127.0.0.1", port), Page)
    made.daemon_threads = True
    threading.Thread(target=made.serve_forever, daemon=True).start()
    return made


def seat(address):
    """The player program that a game starts: it carries every turn to the page's server and brings the answer back."""
    for line in sys.stdin:
        request = urllib.request.Request(address + "/turn", line.encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=86400) as answer:
            print(json.dumps({"reply": answer.read().decode()}), flush=True)


def told_by(result, name):
    """(role of the person, seconds that the evader stayed free, a sentence) of a finished game."""
    s, brains = result["summary"], result.get("brain", result)
    role = "chaser" if brains["chaser"] == name else "evader"
    how, seconds = s["outcome"], float(s["seconds"])
    free = 30.0 if how in ("evaded", "free", "chaser fell") else seconds
    say = {"tag": f"caught after {seconds:.1f} s", "evaded": "free to the end", "free": "free to the end",
           "chaser fell": f"the chaser fell after {seconds:.1f} s", "evader fell": f"the evader fell after {seconds:.1f} s"}
    return role, free, say.get(how, how)


def play(table, name, out, seeds, first, address, extra):
    """One call of benchmark/play.py, one game at a time, with the page as one of the two brains."""
    seen, me = set(), f"{shlex.quote(sys.executable)} {shlex.quote(str(Path(__file__).resolve()))} --seat {address}"
    table.game, table.games = 0, 2 * seeds
    game = subprocess.Popen([sys.executable, str(ROOT / "benchmark/play.py"), "--match", f"{name},rules", "--player", f"{name}=command:{me}",
                             "--seeds", str(seeds), "--from-seed", str(first), "--workers", "1", "--out", str(out), *extra],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    rows = []
    while True:
        ended = game.poll() is not None
        for f in sorted(Path(out).glob("g*.result.json")):
            if f.name in seen:
                continue
            try:
                result = json.loads(f.read_text())
            except ValueError:                                   # it is being written
                continue
            seen.add(f.name)
            if "summary" in result:
                role, free, say = told_by(result, name)
                rows.append((role, free))
                with table.lock:
                    table.over, table.note = True, say
        if ended:
            break
        time.sleep(0.2)
    if game.returncode:
        raise SystemExit(f"benchmark/play.py ended with {game.returncode}:\n{game.stderr.read()[-1500:]}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", help="your name on the board: letters, digits, - and _")
    parser.add_argument("--seeds", type=int, default=8, help="starts, each in both roles (default 8, the exam of every brain)")
    parser.add_argument("--from-seed", type=int, default=0, help="the first start (default 0; from 1000 on the evader starts anywhere)")
    parser.add_argument("--practice", type=int, default=2, help="starts to practise from first, each in both roles (default 2)")
    parser.add_argument("--out", type=Path, help="folder of the games (default records/NAME_vs_rules)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--pace", type=float, default=0.5, help="speed of the game at first: 1 is the speed of life (default 0.5)")
    parser.add_argument("--no-browser", action="store_true", help="only say where the page is")
    parser.add_argument("--seat", help=argparse.SUPPRESS)
    args, extra = parser.parse_known_args()                      # what is not known here goes to benchmark/play.py (--assets, --arena)
    if args.seat:
        return seat(args.seat)
    if not args.name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,30}", args.name) or args.name in ("rules", "search", "echo"):
        parser.error("give --name: letters, digits, - and _")
    out = args.out or ROOT / "records" / f"{args.name}_vs_rules"
    if out.exists() and any(out.iterdir()):
        parser.error(f"{out} holds games already: the first complete run is the entry (move it away to play again)")
    table, address = Table(args.pace), f"http://127.0.0.1:{args.port}"
    server(table, args.port)
    print(f"Open {address} in a browser. It is your turn there.", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    if args.practice:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            play(table, args.name, Path(d) / "practice", args.practice, 5000, address, extra)
    with table.lock:
        table.practice, table.over = False, True
    rows = play(table, args.name, out, args.seeds, args.from_seed, address, extra)
    mean = {role: sum(free for r, free in rows if r == role) / max(1, sum(r == role for r, _ in rows)) for role in ("chaser", "evader")}
    with table.lock:
        table.summary = {"chase": round(mean["chaser"], 1), "free": round(mean["evader"], 1), "margin": round(mean["evader"] - mean["chaser"], 1), "folder": str(out)}
    print(f"{len(rows)} games in {out}\nas chaser you needed {mean['chaser']:.1f} s, as evader you stayed free {mean['evader']:.1f} s: "
          f"{mean['evader'] - mean['chaser']:+.1f} s against the fixed rules", flush=True)
    time.sleep(2.0)                                              # the page takes the last state


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>You are the brain</title>
<style>
  :root { --ink: #23272f; --soft: #6a7280; --line: #d5dae3; --coral: #e2503a; --blue: #2a6bea; }
  * { box-sizing: border-box } body { margin: 0; font: 16px/1.45 system-ui, sans-serif; color: var(--ink); background: #f6f7f9 }
  main { max-width: 1180px; margin: 0 auto; padding: 16px; display: grid; grid-template-columns: minmax(0, 1fr) 290px; gap: 20px; align-items: start }
  canvas { width: 100%; height: auto; display: block; background: #fff; border: 1px solid var(--line); border-radius: 12px; cursor: crosshair; touch-action: none }
  h1 { font-size: 22px; margin: 4px 0 2px } p { margin: 6px 0; color: var(--soft) } aside { position: sticky; top: 16px }
  .clock { font-size: 46px; font-weight: 700; font-variant-numeric: tabular-nums; line-height: 1.1; margin: 10px 0 }
  .chaser { color: var(--coral) } .evader { color: var(--blue) } .note { min-height: 48px; font-weight: 600; color: var(--ink) }
  button { font: inherit; padding: 8px 14px; border-radius: 9px; border: 1px solid var(--line); background: #fff; cursor: pointer; margin: 0 6px 8px 0 }
  button.main { background: var(--ink); color: #fff; border-color: var(--ink) } kbd { border: 1px solid var(--line); border-radius: 5px; padding: 0 6px; background: #fff; color: var(--ink) }
  @media (max-width: 820px) { main { grid-template-columns: 1fr } aside { position: static } }
</style></head><body><main>
<canvas id="map" width="1400" height="1400" aria-label="The arena from above. Click where your robot should go."></canvas>
<aside><h1 id="who">Waiting for the first game</h1><p id="job"></p><div class="clock" id="clock">30.0 s</div><p id="count"></p><p id="ways"></p><p class="note" id="note"></p>
<div><button class="main" id="run">Start</button><button id="stand">Stand</button><button id="slow">Slower</button><button id="fast">Faster</button></div>
<p id="pace"></p><p><kbd>click</kbd> go there &nbsp; <kbd>S</kbd> stand &nbsp; <kbd>space</kbd> stop and start &nbsp; <kbd>+</kbd> <kbd>-</kbd> pace</p>
<p>The driver finds the way round the structures. The darker a structure, the higher it is; your robot is 1.32 m tall.</p></aside></main>
<script>
const $ = id => document.getElementById(id), canvas = $("map"), g = canvas.getContext("2d");
let now = null, before = null, came = 0, scale = 100, half = [6, 6];
const CORAL = "#e2503a", BLUE = "#2a6bea", INK = "#23272f";
const px = (x, y) => [canvas.width / 2 + x * scale, canvas.height / 2 - y * scale];
function tell(what) { fetch("/told", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(what)}) }
function robot(r, colour, mine) {
  const [x, y] = px(r.x, r.y), a = -r.heading * Math.PI / 180;
  g.save(); g.translate(x, y); g.rotate(a);
  if (mine) { g.beginPath(); g.arc(0, 0, 0.46 * scale, 0, 7); g.strokeStyle = colour; g.globalAlpha = 0.35; g.lineWidth = 0.05 * scale; g.stroke(); g.globalAlpha = 1 }
  g.beginPath(); g.moveTo(0.42 * scale, 0); g.lineTo(-0.20 * scale, 0.24 * scale); g.lineTo(-0.10 * scale, 0); g.lineTo(-0.20 * scale, -0.24 * scale); g.closePath();
  g.fillStyle = colour; g.fill(); g.strokeStyle = "#fff"; g.lineWidth = 2; g.stroke();
  g.beginPath(); g.moveTo(0.42 * scale, 0); g.lineTo((0.42 + 0.5 * r.speed) * scale, 0); g.strokeStyle = colour; g.lineWidth = 0.05 * scale; g.stroke(); g.restore();
}
function trail(points, k, colour) {
  if (points.length < 2) return;
  g.beginPath(); points.forEach((p, i) => { const q = px(p[k], p[k + 1]); i ? g.lineTo(...q) : g.moveTo(...q) }); g.strokeStyle = colour; g.globalAlpha = 0.25; g.lineWidth = 0.07 * scale; g.lineJoin = "round"; g.stroke(); g.globalAlpha = 1;
}
function way(w, from, colour) {                                          // the next two metres of a way, as the models are told it
  if (!w || !w.via) return;
  g.beginPath(); g.moveTo(...px(from.x, from.y)); g.lineTo(...px(...w.via)); g.strokeStyle = colour; g.lineWidth = 0.045 * scale; g.setLineDash([0.14 * scale, 0.12 * scale]); g.globalAlpha = 0.6; g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
}
function mixed(a, b, u) {
  if (!a) return b;
  const d = ((b.heading - a.heading + 540) % 360) - 180;
  return {x: a.x + (b.x - a.x) * u, y: a.y + (b.y - a.y) * u, heading: a.heading + d * u, speed: b.speed};
}
function draw() {
  requestAnimationFrame(draw); g.fillStyle = "#fff"; g.fillRect(0, 0, canvas.width, canvas.height);
  if (!now || !now.map || !now.turn) return;
  const m = now.map; half = [m.area.x[1], m.area.y[1]]; scale = Math.min(canvas.width / (2 * half[0] + 1.6), canvas.height / (2 * half[1] + 1.6));
  (m.floor_map || []).forEach((row, j) => [...row].forEach((c, i) => { if (c === ".") { const [x, y] = px(-half[0] + 0.5 * i, half[1] - 0.5 * j); g.fillStyle = "#e9f6ee"; g.fillRect(x, y, 0.5 * scale + 1, 0.5 * scale + 1) } }));
  g.strokeStyle = "#9aa1ad"; g.lineWidth = 2; { const [x, y] = px(-half[0], half[1]); g.strokeRect(x, y, 2 * half[0] * scale, 2 * half[1] * scale) }
  for (const s of m.structures) { const [x, y] = px(s.x[0], s.y[1]), w = (s.x[1] - s.x[0]) * scale, h = (s.y[1] - s.y[0]) * scale, dark = Math.min(1, s.top / 2.2);
    g.fillStyle = `rgba(74, 84, 104, ${0.16 + 0.42 * dark})`; g.fillRect(x, y, Math.max(w, 5), Math.max(h, 5)); g.strokeStyle = "rgba(40, 48, 62, 0.65)"; g.lineWidth = 1.5; g.strokeRect(x, y, Math.max(w, 5), Math.max(h, 5));
    if (w > 44 && h > 22) { g.fillStyle = INK; g.globalAlpha = 0.7; g.font = "19px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(s.top.toFixed(1) + " m", x + w / 2, y + h / 2); g.globalAlpha = 1 } }
  const role = now.turn.role, mine = role === "chaser" ? CORAL : BLUE, theirs = role === "chaser" ? BLUE : CORAL; trail(now.trail, 0, mine); trail(now.trail, 2, theirs);
  way(now.turn.way_to_goal, now.turn.me, mine); if (role === "evader") way(now.turn.chaser_way, now.turn.other, theirs);
  if (now.goal) { const [x, y] = px(...now.goal); for (const [r, a] of [[0.42, 0.15], [0.28, 0.3], [0.10, 1]]) { g.beginPath(); g.arc(x, y, r * scale, 0, 7); g.fillStyle = mine; g.globalAlpha = a; g.fill() } g.globalAlpha = 1 }
  const u = Math.min(1, (performance.now() - came) / (500 / now.pace)); robot(mixed(before && before.other, now.turn.other, u), theirs, false); robot(mixed(before && before.me, now.turn.me, u), mine, true);
}
function words() {
  if (!now.turn || !now.map) return;
  const role = now.turn.role; $("who").innerHTML = `You are the <span class="${role}">${role}</span>`; $("job").textContent = role === "chaser" ? "Catch the blue robot: any touch counts." : "Stay free of the red robot for 30 seconds.";
  $("clock").textContent = now.turn.time_left.toFixed(1) + " s"; $("count").textContent = (now.practice ? "Practice, game " : "Game ") + Math.min(now.game, now.games) + " of " + now.games;
  $("ways").textContent = now.turn.chaser_way ? `The chaser has ${now.turn.chaser_way.m} m to go to the evader.` : ""; $("run").textContent = now.running ? "Stop" : now.turn.time < 0.01 ? "Start" : "Go on"; $("pace").textContent = `Pace: ${now.pace} times the speed of life`;
  $("note").textContent = now.summary ? `Done. As chaser you needed ${now.summary.chase} s, as evader you stayed free ${now.summary.free} s: ${now.summary.margin > 0 ? "+" : ""}${now.summary.margin} s against the fixed rules. The games are in ${now.summary.folder}.`
    : now.over && now.note ? "Last game: " + now.note + ". The next one is being set up." : !now.running && now.turn.time < 0.01 ? "Click on the map or press Start." : !now.running ? "The world waits." : "";
}
async function look() {
  try { const s = await (await fetch("/state")).json(); if (!now || s.number !== now.number) { before = now && s.turn && s.turn.time > 0.01 ? now.turn : null; came = performance.now() } now = s; words() } catch (e) { $("note").textContent = "The program has ended." }
  setTimeout(look, 60);
}
canvas.addEventListener("pointerdown", e => { const b = canvas.getBoundingClientRect(), x = (e.clientX - b.left) / b.width * canvas.width, y = (e.clientY - b.top) / b.height * canvas.height; tell({go: [(x - canvas.width / 2) / scale, (canvas.height / 2 - y) / scale]}) });
$("run").onclick = () => tell({pause: true}); $("stand").onclick = () => tell({stand: true}); $("slow").onclick = () => tell({faster: false}); $("fast").onclick = () => tell({faster: true});
addEventListener("keydown", e => { if (e.key === " ") { e.preventDefault(); tell({pause: true}) } else if (e.key === "s" || e.key === "S") tell({stand: true}); else if (e.key === "+" || e.key === "=") tell({faster: true}); else if (e.key === "-") tell({faster: false}) });
look(); draw();
</script></body></html>
"""

if __name__ == "__main__":
    main()
