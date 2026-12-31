#!/usr/bin/env python3
"""A player program for `benchmark/play.py --player NAME=command:...` that asks a Claude model through the Claude Code
command-line client (`claude -p`), with the login of this machine and no API key.

Every turn is one new run of the client that is not kept (`--no-session-persistence`): `system` goes in as the system
prompt, in place of Claude Code's own, `input` is the one user message, unchanged, and the model's visible reply is
passed on as it was written.  The client has no tools (`--tools ""`), and the user's CLAUDE.md, settings, hooks,
skills, plugins and MCP servers are switched off (`--safe-mode`, no setting sources).

  python benchmark/play.py --match opus56,rules --seeds 8 --out runs/opus56 \
      --player "opus56=command:python examples/claude_player.py --model claude-opus-5-6 --effort medium --log runs/opus56/calls"

What the client (2.1.358) still adds to every request, and has no switch for under a login: one line that names it as a
Claude agent, a note with the account's e-mail address, and a note on the environment (working directory, platform, how
to handle files, the model's name, the date).  None of it is about the game, and none of it is written to the log.

A fault on the way (the client fails, times out, the service's limit is reached, or another model answered) is not an
answer: the call is made again.  A request that the service refuses three times running is the turn's missing answer,
as in matches 1 and 2.  With --log DIR every call is written to DIR/calls-<pid>-<role>.jsonl: seconds, tokens (those of
the thinking apart), why the model stopped, the model calls it took, and the SHA-256 of the observation.  Beside every
reply the program says how many tokens the model wrote for it, thinking included, for a game on the thinking clock.
In the onboard RGB camera track the turn's picture goes before the text in the same message.  Standard library only.
"""
import argparse
import atexit
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

LIMITS = ("usage limit", "session limit", "weekly limit", "limit reached", "rate limit", "rate_limit", "hit your",
          "overloaded", "not logged in", "please run /login", "oauth token has expired")
DROP = {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "ANTHROPIC_MODEL", "MAX_THINKING_TOKENS",
        "CLAUDECODE", "CLAUDE_PID", "CLAUDE_EFFORT"}                       # the login, not a key; and no outer session
REFUSALS = 3


class Client:
    def __init__(self, args):
        self.args = args
        self.binary = shutil.which("claude") or "claude"
        self.base = tempfile.mkdtemp(prefix="wct-claude-")
        atexit.register(shutil.rmtree, self.base, ignore_errors=True)
        self.cwd = os.path.join(self.base, "cwd")
        os.mkdir(self.cwd)
        self.env = {k: v for k, v in os.environ.items()
                    if k not in DROP and not k.startswith(("CLAUDE_CODE_", "CLAUDE_PLUGIN_"))}
        self.env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"

    def command(self, system, picture=False):
        path = os.path.join(self.base, "system-" + hashlib.sha1(system.encode()).hexdigest()[:16] + ".md")
        if not os.path.exists(path):
            open(path, "w").write(system)
        return [self.binary, "-p", "--model", self.args.model, "--effort", self.args.effort, "--tools", "",
                "--system-prompt-file", path, "--safe-mode", "--setting-sources", "", "--strict-mcp-config",
                "--disable-slash-commands", "--no-session-persistence",
                *(("--input-format", "stream-json", "--output-format", "stream-json", "--verbose") if picture       # the client takes a picture in no other way
                  else ("--output-format", "json"))]

    def once(self, system, text, image=None):
        """One run of the client: (reply, what it said about the call, None) or (None, None, the fault)."""
        if image:
            text = json.dumps({"type": "user", "message": {"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image}},
                {"type": "text", "text": text}]}}) + "\n"
        try:
            done = subprocess.run(self.command(system, bool(image)), cwd=self.cwd, env=self.env, input=text, capture_output=True,
                                  text=True, timeout=self.args.timeout)
        except subprocess.TimeoutExpired:
            return None, None, f"the client timed out after {self.args.timeout:.0f} s"
        try:
            out = json.loads(done.stdout.strip().splitlines()[-1] if image else done.stdout)       # of a stream the last line is the result
            if image and out.get("type") != "result":
                return None, None, f"the client ended without a result (exit {done.returncode})"
        except (json.JSONDecodeError, IndexError):
            return None, None, (done.stderr.strip() or done.stdout.strip())[-300:] or f"no result (exit {done.returncode})"
        models = sorted(out.get("modelUsage") or {})
        call = {"finish": out.get("stop_reason"), "model_calls": out.get("num_turns"), "usage": tokens(out.get("usage") or {})}
        if call["finish"] == "refusal":
            return "", call, None
        if out.get("is_error"):
            return None, None, f"{out.get('api_error_status') or ''} {out.get('result')}".strip()
        if models != [self.args.model]:
            return None, None, f"answered by {', '.join(models) or 'no model'}"
        return out.get("result") or "", call, None

    def ask(self, system, text, image=None):
        """One reply of the model: (visible text, what became of the call)."""
        tries, refused, began, faults = 0, 0, time.time(), []
        while True:
            tries += 1
            reply, call, fault = self.once(system, text, image)
            if fault is None and call["finish"] == "refusal":
                refused += 1
                fault = "refusal"
                if refused == REFUSALS:
                    return "", {"tries": tries, **call, "faults": faults}
            elif fault is None:
                return reply, {"tries": tries, **call, **({"faults": faults} if faults else {})}
            else:
                refused = 0
            if time.time() - began > self.args.give_up:
                raise SystemExit(f"claude_player: no answer after {tries} tries: {fault}")
            faults.append(fault[:300])
            limit = any(word in fault.lower() for word in LIMITS)
            print(f"claude_player: try {tries} failed: {fault[:300]}", file=sys.stderr, flush=True)
            time.sleep(120.0 if limit else min(60.0, 5.0 * tries))


def tokens(usage):
    """The client's count of one call; `output_tokens` holds the thinking too."""
    kept = {k: usage.get(k) or 0 for k in ("cache_creation_input_tokens", "cache_read_input_tokens", "input_tokens", "output_tokens")}
    thinking = (usage.get("output_tokens_details") or {}).get("thinking_tokens")
    return {**kept, **({} if thinking is None else {"thinking_tokens": thinking})}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="the model's full name, for example claude-opus-5-6")
    parser.add_argument("--effort", default="medium", help="the client's --effort")
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds to wait for one reply")
    parser.add_argument("--give-up", type=float, default=7200.0, help="seconds of faults on the way before the program ends")
    parser.add_argument("--log", help="a folder for calls-<pid>-<role>.jsonl")
    args = parser.parse_args()
    client, log = Client(args), None
    for line in sys.stdin:
        turn = json.loads(line)
        began, image = time.time(), turn.get("image")
        reply, call = client.ask(turn["system"], turn["input"], image)
        if args.log:
            if log is None:
                os.makedirs(args.log, exist_ok=True)
                log = open(os.path.join(args.log, f"calls-{os.getpid()}-{turn['role']}.jsonl"), "a", buffering=1)
            observation = turn["messages"][-1]["content"]
            log.write(json.dumps({"role": turn["role"], "model": args.model, "effort": args.effort,
                                  "observation_sha256": hashlib.sha256(observation.encode()).hexdigest(),
                                  "seconds": round(time.time() - began, 3), "reply_chars": len(reply), **call}) + "\n")
        print(json.dumps({"reply": reply, "tokens": call["usage"]["output_tokens"]}), flush=True)


if __name__ == "__main__":
    main()
