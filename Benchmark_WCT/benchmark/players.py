"""Players that need no model service: the recorded replies of a played game, and a program of your own.

A player of a game gets an observation every 0.5 s of simulated time and answers where its robot should go
(humanoid/agents.py).  A language model plays through brief.BriefPlayer: it is told the rules and the map once, then
gets one observation a turn, and its reply is read for the first JSON object in it.  BriefPlayer asks a function
`reply(system, messages) -> str` for each reply; that function can be anything:

  Recorded   the replies one player gave in a recorded game, in order.  The game is played again from them, and the
             simulation must show the player exactly what the recorded player saw; if it does not, Diverged says at
             which decision and how.
  Command    a program of your own, started once per player and game.  For every turn it reads one JSON line
             {"role": ..., "system": ..., "messages": [...], "input": ...} on its standard input and writes one JSON
             line {"reply": "..."} to its standard output; for a game under a clock (play.py --clock) the line also
             says "tokens": how many it wrote for this reply, thinking included and all calls added up, and 0 if it is a
             program that writes none; such a program says "seconds" as well: the processor time that this reply took it, of
             all its threads and processes together, without what it got ready from the map alone when the game began.  messages are the last turns, {"role": "user" or
             "assistant", "content": ...}, the newest observation last; input is the same turns written as one text,
             as the models of match 1 got them (input_text).  examples/command_player.py is one such program.  A program may
             keep a memory of its own from turn to turn, but if a match is cut and goes on it is started anew, in the
             middle of a game, and finds in messages what it knows of the turns before.
             In the onboard RGB camera track (rgb.py) a turn also has "image": this turn's picture, a PNG in base64;
             benchmark/seeker.py is such a program.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path

import brief


class Diverged(RuntimeError):
    """The game played again is no longer the recorded one."""


def fingerprint(system, messages, picture=b""):
    """The SHA-256 of a question as a brain gets it, 16 digits.  A record has that of the text; the camera track keeps that of its pictures beside it."""
    return hashlib.sha256(json.dumps([system, messages]).encode() + picture).hexdigest()[:16]


def first_difference(seen, recorded, path="observation"):
    if isinstance(seen, dict) and isinstance(recorded, dict):
        for key in sorted(set(seen) | set(recorded)):
            if seen.get(key, "<missing>") != recorded.get(key, "<missing>"):
                return first_difference(seen.get(key, "<missing>"), recorded.get(key, "<missing>"), f"{path}.{key}")
    return f"{path}: {seen!r} here, {recorded!r} in the record"


class Recorded:
    """reply(system, messages) from a recorded game: the replies of one player, decision by decision."""

    def __init__(self, rows):
        self.rows, self.turn, self.tokens, self.seconds, self.asked = rows, 0, None, None, None

    def check(self, observation):
        if self.turn >= len(self.rows):
            raise Diverged(f"the game goes on after the record's last decision ({len(self.rows)})")
        recorded = self.rows[self.turn]["observation"]
        if observation != recorded:
            raise Diverged(f"decision {self.turn + 1} at {recorded['time']} s: {first_difference(observation, recorded)}")

    def __call__(self, system, messages, picture=None):
        row = self.rows[self.turn]
        self.turn += 1
        self.tokens, self.seconds, self.asked = row.get("tokens"), row.get("seconds"), fingerprint(system, messages) if "asked" in row else None
        if self.asked != row.get("asked"):
            raise Diverged(f"decision {self.turn}: the question reads otherwise than the one that was answered then")
        return row["reply"] if "reply" in row else json.dumps(row["answer"])


class Replayed(brief.BriefPlayer):
    """A BriefPlayer that gives the recorded replies and checks what it sees."""

    def __init__(self, rows, role, seconds, arena_map, floor, **setting):
        super().__init__(Recorded(rows), role, seconds, arena_map, floor, **setting)

    def act(self, observation):
        self.reply.check(observation)
        recorded = self.reply.rows[self.reply.turn]["answer"]
        answer = super().act(observation)
        if answer != recorded:
            raise Diverged(f"decision {self.reply.turn}: the reply reads as {answer}, the record has {recorded}")
        return answer


class Again:
    """One of the benchmark's own players (the fixed rules, the planner, ...) in a game that is played again: it is asked anew, and its
    answers must be those of the record.  A record cannot make its opponent play worse than it does."""

    def __init__(self, rows, player):
        self.rows, self.player, self.seen = rows, player, Recorded(rows)
        self.takes_time, self.tokens, self.computed = getattr(player, "takes_time", False), 0, None

    def act(self, observation):
        self.seen.check(observation)
        recorded, self.computed = self.rows[self.seen.turn]["answer"], self.rows[self.seen.turn].get("seconds")      # what it took then, not what it takes here
        self.seen.turn += 1
        answer = json.loads(json.dumps(self.player.act(observation)))
        if answer != recorded:
            raise Diverged(f"decision {self.seen.turn} at {observation['time']} s: the benchmark's own player answers {answer}, the record says {recorded}")
        return answer


class Ledger:
    """A program whose replies are written down as they come, one line each, never to be changed: if the game is cut, by a limit or by a crash,
    `play.py --resume` plays it again from them and asks the program only what it has not answered yet.  So a game has one course, however
    often it is cut, and nobody chooses among several."""

    def __init__(self, program, path):
        self.program, self.path, self.turn, self.tokens, self.seconds, self.asked = program, Path(path), 0, None, None, None
        lines = self.path.read_text().splitlines(keepends=True) if self.path.exists() else []
        self.told = [json.loads(line) for line in lines if line.endswith("\n")]
        self.kept = len(self.told)                       # replies that were there when this program began
        if len(lines) > self.kept:                       # it was cut in the middle of a line
            self.path.write_text("".join(lines[: self.kept]))

    def __call__(self, system, messages, picture=None):
        asked, self.asked = fingerprint(system, messages, picture or b""), fingerprint(system, messages)
        if self.turn < self.kept:
            row = self.told[self.turn]
            if row["asked"] != asked:
                raise Diverged(f"{self.path.name}: question {self.turn + 1} is not the one that was answered before the game was cut")
        else:
            reply = self.program(system, messages, picture)
            row = {"asked": asked, "reply": reply, "tokens": self.program.tokens, "seconds": self.program.seconds}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a") as file:
                file.write(json.dumps(row) + "\n")
                file.flush()
                os.fsync(file.fileno())
        self.turn += 1
        self.tokens, self.seconds = row["tokens"], row["seconds"]
        return row["reply"]

    def close(self):
        self.program.close()


def input_text(messages):
    """The turns as one text, as each model of match 1 got them with the system text as its system prompt: the earlier
    turns verbatim, oldest first, then the current observation."""
    earlier, lines = messages[:-1], []
    if earlier:
        lines.append("Your earlier turns of this chase, oldest first:")
        for k in range(0, len(earlier) - 1, 2):
            lines += ["", "Observation:", earlier[k]["content"], "Your answer:", earlier[k + 1]["content"] or "(none)"]
        lines.append("")
    lines += ["Current observation:", messages[-1]["content"], "",
              "Answer the current observation with one JSON object and nothing else."]
    return "\n".join(lines) + "\n"


class Command:
    """reply(system, messages) by a program of your own; see the top of this file."""

    def __init__(self, command, role):
        self.role, self.tokens, self.seconds = role, None, None
        self.process = subprocess.Popen(shlex.split(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                        bufsize=1)

    def __call__(self, system, messages, picture=None):
        turn = {"role": self.role, "system": system, "messages": messages, "input": input_text(messages)}
        if picture is not None:                          # the onboard RGB camera track: this turn's picture, a PNG
            turn["image"] = base64.b64encode(picture).decode()
        self.process.stdin.write(json.dumps(turn) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"the program of the {self.role} ended (exit {self.process.poll()})")
        said = json.loads(line)
        self.tokens, self.seconds = said.get("tokens"), said.get("seconds")
        return said.get("reply", "")

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
