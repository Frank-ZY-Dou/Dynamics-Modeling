#!/usr/bin/env python3
"""A player program for `benchmark/play.py --player NAME=command:...` that asks an OpenAI model through the Codex
command-line client (`codex exec`), with the login of this machine and no API key.

Every turn is one new Codex thread that is not kept (`--ephemeral`): `system` goes in as the model's instructions, in
place of Codex's own (`model_instructions_file`), `input` is the one user message, unchanged, and the model's visible
reply is passed on as it was written.  The client's tools are switched off, and so is everything it would add to the
request by itself: the user's configuration and rules, project documents, and the permission, environment,
collaboration and skills texts.  What the client still sends beyond `system` and `input` is fixed, the same for every
turn; --capture writes one request as the client sends it, so it can be read and counted.

  python benchmark/play.py --match astra,rules --seeds 8 --out runs/astra \
      --player "astra=command:python examples/codex_player.py --model gpt-6.3-astra --effort medium --log runs/astra/calls"

This machine's global Codex instructions ($CODEX_HOME/AGENTS.md) are put into every thread by the client whatever
the configuration says, and at its start the client reads the user's whole saved history.  Both are hidden from the
client's process alone: it runs in a private mount namespace where an empty file and an empty folder lie over them
(the same program, called with --mask).  Nothing on disk changes, and the login files are the real ones.

A fault on the way (the client fails, times out, or the service's limit is reached) is not an answer: the call is made
again.  With --log DIR every call is written to DIR/calls-<pid>-<role>.jsonl with the fields of
examples/openai_player.py, and `items`: what the thread held besides thinking and the reply, [] when the model made
one reply and nothing else (`held`: those items as the client wrote them down); `faults` holds what went wrong in the
tries that failed.  Beside every reply the program
says how many tokens the model wrote for it, thinking included, for a game on the thinking clock.  In the onboard RGB
camera track the turn's picture goes to the client as a file (`--image`), which puts it before the text.  Standard library only.
"""
import argparse
import atexit
import base64
import ctypes
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

FEATURES_OFF = ("shell_tool", "unified_exec", "multi_agent", "apps", "plugins", "recommended_plugins", "browser_use",
                "computer_use", "image_generation", "sleep_tool", "skill_search", "tool_suggest", "hooks", "goals",
                "memories", "code_mode_host")
CONFIG = ("project_doc_max_bytes=0", 'web_search="disabled"', "include_permissions_instructions=false",
          "include_apps_instructions=false", "include_environment_context=false",
          "include_collaboration_mode_instructions=false", "skills.include_instructions=false",
          "tools.update_plan.enabled=false", "tools.experimental_request_user_input.enabled=false")
LIMITS = ("usage limit", "session limit", "weekly limit", "daily limit", "monthly limit", "limit reached", "rate limit",
          "quota", "hit your", "account is on hold", "not logged in", "please run /login", "oauth token has expired")
MS_BIND, MS_REC, MS_PRIVATE = 4096, 16384, 1 << 18
CLONE_NEWNS, CLONE_NEWUSER = 0x00020000, 0x10000000


def mask(argv):
    """--mask EMPTY N TARGET_1 .. TARGET_N CMD ..: run CMD with EMPTY (or the folder EMPTY.d) bound over every target."""
    empty, n = argv[0], int(argv[1])
    targets, command = argv[2:2 + n], argv[2 + n:]
    uid, gid = os.getuid(), os.getgid()
    libc = ctypes.CDLL(None, use_errno=True)

    def ids(inner_uid, outer_uid, inner_gid, outer_gid):
        try:
            open("/proc/self/setgroups", "w").write("deny")
        except OSError:
            pass
        open("/proc/self/uid_map", "w").write(f"{inner_uid} {outer_uid} 1")
        open("/proc/self/gid_map", "w").write(f"{inner_gid} {outer_gid} 1")

    def mount(source, target, flags):
        if libc.mount(source, target, None, flags, None) != 0:
            error = ctypes.get_errno()
            raise OSError(error, f"mount {target.decode()}: {os.strerror(error)}")

    def unshare(flags):                                 # os.unshare is not in every Python
        if libc.unshare(flags) != 0:
            error = ctypes.get_errno()
            raise OSError(error, f"unshare: {os.strerror(error)}")

    unshare(CLONE_NEWUSER | CLONE_NEWNS)                # root over a mount namespace of its own
    ids(0, uid, 0, gid)
    mount(None, b"/", MS_REC | MS_PRIVATE)
    for target in targets:
        mount((empty + ".d" if os.path.isdir(target) else empty).encode(), target.encode(), MS_BIND)
    unshare(CLONE_NEWUSER)                              # and back to the caller's own user
    ids(uid, 0, gid, 0)
    os.execvp(command[0], command)


def mask_prefix(base):
    """The words to put before the client's command so that it does not see the global instructions or the saved
    history of this machine's Codex home; an error if they are there and cannot be hidden."""
    home = os.path.expanduser(os.environ.get("CODEX_HOME") or "~/.codex")
    files = [os.path.realpath(p) for p in (os.path.join(home, "AGENTS.md"), os.path.join(home, "AGENTS.override.md"))
             if os.path.exists(p)]
    folders = [os.path.realpath(p) for p in (os.path.join(home, "sessions"),) if os.path.isdir(p)]
    if not files and not folders:
        return []
    empty = os.path.join(base, "empty.md")
    open(empty, "w").close()
    os.makedirs(empty + ".d", exist_ok=True)
    targets = files + folders
    prefix = [sys.executable, "-I", os.path.abspath(__file__), "--mask", empty, str(len(targets))] + targets
    check = subprocess.run(prefix + ["sh", "-c", "id -u; " + "; ".join(
        [f"wc -c < {shlex.quote(t)}" for t in files] + [f"ls -A {shlex.quote(t)} | wc -l" for t in folders])],
        capture_output=True, text=True)
    if check.returncode != 0 or check.stdout.split() != [str(os.getuid())] + ["0"] * len(targets):
        raise SystemExit("codex_player: cannot hide the global Codex instructions from the client: "
                         + (check.stderr.strip()[-300:] or check.stdout.strip()[:200]))
    return prefix


def events(stdout):
    """The client's stream of one thread: the reply, the tokens, a fault, and whatever else the thread held."""
    out = {"reply": None, "usage": {}, "fault": None, "items": [], "replies": 0, "held": []}
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind, item = event.get("type"), event.get("item") or {}
        if kind == "item.completed" and item.get("type") == "agent_message":
            out["reply"] = item.get("text")
            out["replies"] += 1
        elif kind == "item.completed" and item.get("type") != "reasoning" and item.get("severity") != "warning":
            out["items"].append(str(item.get("type")))          # anything but thinking: a tool of the client at work
            out["held"].append(json.dumps(item)[:1200])         # and what it was, as the client wrote it down
        elif kind == "turn.completed":
            out["usage"] = event.get("usage") or {}
        elif kind == "turn.failed":
            out["fault"] = str((event.get("error") or {}).get("message") or event)
        elif kind == "error":
            out["fault"] = str(event.get("message") or event)
    return out


class Client:
    def __init__(self, args):
        self.args = args
        self.binary = shutil.which("codex") or "codex"
        self.base = tempfile.mkdtemp(prefix="wct-codex-")
        atexit.register(shutil.rmtree, self.base, ignore_errors=True)
        for name in ("cwd", "files", "sqlite"):
            os.mkdir(os.path.join(self.base, name))
        self.prefix = mask_prefix(self.base)
        drop = {"OPENAI_API_KEY", "CODEX_API_KEY", "CLAUDECODE", "CLAUDE_PID"}       # the login, not a key
        self.env = {k: v for k, v in os.environ.items()
                    if k not in drop and not k.startswith(("CLAUDE_CODE_", "CLAUDE_PLUGIN_"))}

    def picture(self, image):
        """The turn's picture of the camera track as a file, for the client's --image; None in the other track."""
        if not image:
            return None
        path = os.path.join(self.base, "files", "picture.png")       # one name for every turn: the client tells the model the file's path
        open(path, "wb").write(base64.b64decode(image))
        return path

    def command(self, system, extra=(), picture=None):
        path = os.path.join(self.base, "files", "system-" + hashlib.sha1(system.encode()).hexdigest()[:16] + ".md")
        if not os.path.exists(path):
            open(path, "w").write(system)
        words = self.prefix + [self.binary, "exec", "--json", "--skip-git-repo-check", "--ignore-user-config",
                               "--ignore-rules", "--ephemeral", "-m", self.args.model]
        words += [f"--image={picture}"] if picture else []         # "=": the option takes no further words; the client puts it before the text
        words += [
                               "-c", "model_instructions_file=" + json.dumps(path),
                               "-c", "sqlite_home=" + json.dumps(os.path.join(self.base, "sqlite")),
                               "-c", "model_reasoning_effort=" + json.dumps(self.args.effort)]
        for item in CONFIG + tuple(extra):
            words += ["-c", item]
        for feature in FEATURES_OFF:
            words += ["--disable", feature]
        return words + ["--sandbox", "read-only", "-C", os.path.join(self.base, "cwd"), "-"]

    def ask(self, system, text, image=None):
        """One reply of the model: (visible text, what the client said about the call)."""
        picture = self.picture(image)
        return self.answer(self.command(system, picture=picture), text)

    def answer(self, command, text):
        tries, began, faults = 0, time.time(), []
        while True:
            tries += 1
            try:
                done = subprocess.run(command, cwd=os.path.join(self.base, "cwd"), env=self.env, input=text,
                                      capture_output=True, text=True, timeout=self.args.timeout)
                out = events(done.stdout)
                if not out["fault"] and out["usage"]:
                    return out["reply"] or "", {"tries": tries, "finish": "stop" if out["reply"] else "no reply",
                                                "usage": out["usage"], "items": out["items"], "replies": out["replies"],
                                                **({"held": out["held"]} if out["held"] else {}), **({"faults": faults} if faults else {})}
                fault = out["fault"] or done.stderr.strip()[-400:] or f"no reply (exit {done.returncode})"
            except subprocess.TimeoutExpired:
                fault = f"the client timed out after {self.args.timeout:.0f} s"
            if time.time() - began > self.args.give_up:
                raise SystemExit(f"codex_player: no answer after {tries} tries: {fault}")
            faults.append(fault[:300])
            limit = any(word in fault.lower() for word in LIMITS)
            print(f"codex_player: try {tries} failed{', a limit: waiting' if limit else ''}: {fault[:300]}", file=sys.stderr, flush=True)
            time.sleep(300.0 if limit else min(60.0, 5.0 * tries))


def capture(client, system, text, out, image=None):
    """Write to `out` the request the client sends for one turn: it is sent to a server of this program that keeps it
    and answers with an error, so no model is asked.  The login's header is not written."""
    import http.server
    import threading
    bodies = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.headers.get("Content-Encoding") == "zstd":
                raw = subprocess.run(["zstd", "-d", "-c"], input=raw, capture_output=True).stdout
            bodies.append({"path": self.path, "body": raw.decode(errors="replace")})
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error": {"message": "captured", "type": "invalid_request_error"}}')

        def do_GET(self):
            self.send_response(404)
            self.end_headers()

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    root = f"http://127.0.0.1:{server.server_address[1]}/v1"
    extra = ('model_providers.capture={name="capture", base_url=' + json.dumps(root) + ', wire_api="responses", requires_openai_auth=true}',
             'model_provider="capture"')
    done = subprocess.run(client.command(system, extra, client.picture(image)), cwd=os.path.join(client.base, "cwd"), env=client.env, input=text,
                          capture_output=True, text=True, timeout=180)
    server.shutdown()
    json.dump(bodies, open(out, "w"), indent=1)
    print(f"{len(bodies)} requests written to {out}; the client ended with exit {done.returncode}")
    if not bodies:
        print(done.stdout[-600:], done.stderr[-600:])


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--mask":
        mask(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="the model's name at the Codex client, for example gpt-6.3-astra")
    parser.add_argument("--effort", default="medium", help="the client's model_reasoning_effort")
    parser.add_argument("--timeout", type=float, default=900.0, help="seconds to wait for one reply")
    parser.add_argument("--give-up", type=float, default=7200.0, help="seconds of faults on the way before the program ends")
    parser.add_argument("--log", help="a folder for calls-<pid>-<role>.jsonl")
    parser.add_argument("--capture", help="read one turn, write the request the client would send for it to this file, ask no model")
    args = parser.parse_args()
    client, log = Client(args), None
    for line in sys.stdin:
        turn = json.loads(line)
        if args.capture:
            capture(client, turn["system"], turn["input"], args.capture, turn.get("image"))
            return
        began = time.time()
        reply, call = client.ask(turn["system"], turn["input"], turn.get("image"))
        if args.log:
            if log is None:
                os.makedirs(args.log, exist_ok=True)
                log = open(os.path.join(args.log, f"calls-{os.getpid()}-{turn['role']}.jsonl"), "a", buffering=1)
            observation = turn["messages"][-1]["content"]
            log.write(json.dumps({"role": turn["role"], "observation_sha256": hashlib.sha256(observation.encode()).hexdigest(),
                                  "seconds": round(time.time() - began, 3), "reply_chars": len(reply), **call}) + "\n")
        # for a game under a clock (play.py --clock): what the model wrote for this reply, thinking included, as the client counts it;
        # if the thread held more than one model call (`items`), this is the sum of them
        tokens = call["usage"].get("output_tokens") or 0
        print(json.dumps({"reply": reply, "tokens": tokens, **({} if tokens else {"seconds": 0.0})}), flush=True)


if __name__ == "__main__":
    main()
