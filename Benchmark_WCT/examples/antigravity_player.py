#!/usr/bin/env python3
"""A player program for `benchmark/play.py --player NAME=command:...` that asks a Gemini model through the Antigravity
command-line client (`agy -p`), with the login of this machine and no API key.

Every turn is one new run of the client.  `system` goes in as the text of an agent of our own, which the client takes
in place of its system prompt (`excludeDefaultComponents: true`) and which has no tools (`tools: []`); `input` is the
one user message, unchanged; and the model's visible reply is passed on as it was written.

  python benchmark/play.py --match neon,rules --seeds 1 --from-seed 1000 --out runs/neon \
      --player "neon=command:python examples/antigravity_player.py --model gemini-4-neon-medium --log runs/neon/calls"

The effort is part of the model's name there (`agy models` lists them).  What the client (1.6.6) still adds to every
request is about 400 tokens; as it is, without an agent of ours, it adds some 12,600.

Under WSL the client of Windows can be used, with its login: --client /mnt/c/.../agy.exe, and --work with a folder
below /mnt/c, for the client has to find the agent's file there.

A fault on the way (the client fails, times out, says nothing, the account's limit is reached, or another model or
agent ran) is not an answer: the call is made again.  With --log DIR every call is written to
DIR/calls-<pid>-<role>.jsonl: seconds, tokens (those of the thinking apart), the model calls and the tool calls that it
took, and the SHA-256 of the observation.  Beside every reply the program says how many tokens the model wrote for it,
thinking included, for a game on the thinking clock.  The global track only.  Standard library only.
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

LIMITS = ("quota", "resource_exhausted", "limit reached", "rate limit", "429", "overloaded", "authentication required", "not logged in")
AGENT = "wct"
HEAD = f"---\nname: {AGENT}\ndescription: Answers one turn of the game\nmainAgent: true\nexcludeDefaultComponents: true\ntools: []\n---\n"
KEPT = ("input_tokens", "cache_read_tokens", "output_tokens", "thinking_tokens")      # output_tokens holds the thinking too


class Client:
    def __init__(self, args):
        self.args = args
        self.binary = shutil.which(args.client) or args.client
        self.base = tempfile.mkdtemp(prefix="wct-agy-", dir=args.work)
        atexit.register(shutil.rmtree, self.base, ignore_errors=True)

    def folder(self, system):
        """The folder in which the client finds our agent, with the rules of this game as its text."""
        folder = os.path.join(self.base, hashlib.sha1(system.encode()).hexdigest()[:16])
        path = os.path.join(folder, ".agents", "agents", AGENT + ".md")
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path))
            with open(path, "w", encoding="utf-8") as file:
                file.write(HEAD + system + "\n")
        return folder

    def once(self, system, text):
        """One run of the client: (reply, what it said about the call, None) or (None, None, the fault)."""
        command = [self.binary, "--model", self.args.model, "--agent", AGENT, "--disable-slash-commands", "--output-format", "stream-json",
                   "--print-timeout", f"{self.args.timeout:.0f}s", "-p", text]
        try:
            done = subprocess.run(command, cwd=self.folder(system), stdin=subprocess.DEVNULL, capture_output=True, timeout=self.args.timeout + 30)
        except subprocess.TimeoutExpired:
            return None, None, f"the client timed out after {self.args.timeout:.0f} s"
        out, err = done.stdout.decode("utf-8", "replace"), done.stderr.decode("utf-8", "replace")
        events = []
        for line in out.splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        begun = next((e["init"] for e in events if e.get("event") == "init"), {})
        steps = [e["step_update"] for e in events if e.get("event") == "step_update" and e["step_update"].get("state") == "DONE"]
        end = next((e["result"] for e in reversed(events) if e.get("event") == "result"), None)
        if end is None:
            return None, None, (err.strip() or out.strip())[-300:] or f"no result (exit {done.returncode})"
        usage = {k: (end.get("usage") or {}).get(k) or 0 for k in KEPT}
        if end.get("status") != "SUCCESS" or done.returncode:
            return None, None, f"{end.get('status')} (exit {done.returncode}) {end.get('error') or end.get('response') or err}".strip()[-300:]
        if (begun.get("model"), begun.get("agent")) != (self.args.model, AGENT):
            return None, None, f"answered by {begun.get('model')} as {begun.get('agent')}"
        if not usage["output_tokens"]:
            return None, None, "an empty answer of no tokens"
        kinds = [s.get("step_type") for s in steps]
        return end.get("response") or "", {"finish": end["status"], "model_calls": kinds.count("agent_response"),
                                           "tool_calls": sum(k not in ("agent_response", "user_input") for k in kinds), "usage": usage}, None

    def ask(self, system, text):
        """One reply of the model: (visible text, what became of the call)."""
        tries, began, faults = 0, time.time(), []
        while True:
            tries += 1
            reply, call, fault = self.once(system, text)
            if fault is None:
                return reply, {"tries": tries, **call, **({"faults": faults} if faults else {})}
            if time.time() - began > self.args.give_up:
                raise SystemExit(f"antigravity_player: no answer after {tries} tries: {fault}")
            faults.append(fault[:300])
            limit = any(word in fault.lower() for word in LIMITS)
            print(f"antigravity_player: try {tries} failed: {fault[:300]}", file=sys.stderr, flush=True)
            time.sleep(120.0 if limit else min(60.0, 5.0 * tries))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="the model's name at the client, with its effort, for example gemini-4-neon-medium")
    parser.add_argument("--client", default="agy", help="the client's program")
    parser.add_argument("--work", help="where the agent's file is put while the program runs (default: the system's folder for such files)")
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds to wait for one reply")
    parser.add_argument("--give-up", type=float, default=7200.0, help="seconds of faults on the way before the program ends")
    parser.add_argument("--log", help="a folder for calls-<pid>-<role>.jsonl")
    args = parser.parse_args()
    client, log = Client(args), None
    for line in sys.stdin:
        turn = json.loads(line)
        if turn.get("image"):
            raise SystemExit("antigravity_player: the camera track is not supported")
        began = time.time()
        reply, call = client.ask(turn["system"], turn["input"])
        if args.log:
            if log is None:
                os.makedirs(args.log, exist_ok=True)
                log = open(os.path.join(args.log, f"calls-{os.getpid()}-{turn['role']}.jsonl"), "a", buffering=1)
            observation = turn["messages"][-1]["content"]
            log.write(json.dumps({"role": turn["role"], "model": args.model, "observation_sha256": hashlib.sha256(observation.encode()).hexdigest(),
                                  "seconds": round(time.time() - began, 3), "reply_chars": len(reply), **call}) + "\n")
        print(json.dumps({"reply": reply, "tokens": call["usage"]["output_tokens"]}), flush=True)


if __name__ == "__main__":
    main()
