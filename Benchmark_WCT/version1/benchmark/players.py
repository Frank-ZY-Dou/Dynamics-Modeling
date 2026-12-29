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
             says "tokens": how many it wrote for this reply, thinking included, and 0 if it is a program that writes
             none.  messages are the last turns, {"role": "user" or
             "assistant", "content": ...}, the newest observation last; input is the same turns written as one text,
             as the models of match 1 got them (input_text).  examples/command_player.py is one such program.
             In the onboard RGB camera track (rgb.py) a turn also has "image": this turn's picture, a PNG in base64;
             benchmark/seeker.py is such a program.
"""
from __future__ import annotations

import base64
import json
import shlex
import subprocess

import brief


class Diverged(RuntimeError):
    """The game played again is no longer the recorded one."""


def first_difference(seen, recorded, path="observation"):
    if isinstance(seen, dict) and isinstance(recorded, dict):
        for key in sorted(set(seen) | set(recorded)):
            if seen.get(key, "<missing>") != recorded.get(key, "<missing>"):
                return first_difference(seen.get(key, "<missing>"), recorded.get(key, "<missing>"), f"{path}.{key}")
    return f"{path}: {seen!r} here, {recorded!r} in the record"


class Recorded:
    """reply(system, messages) from a recorded game: the replies of one player, decision by decision."""

    def __init__(self, rows):
        self.rows, self.turn, self.tokens = rows, 0, None

    def check(self, observation):
        if self.turn >= len(self.rows):
            raise Diverged(f"the game goes on after the record's last decision ({len(self.rows)})")
        recorded = self.rows[self.turn]["observation"]
        if observation != recorded:
            raise Diverged(f"decision {self.turn + 1} at {recorded['time']} s: {first_difference(observation, recorded)}")

    def __call__(self, system, messages, picture=None):
        row = self.rows[self.turn]
        self.turn += 1
        self.tokens = row.get("tokens")
        return row["reply"] if "reply" in row else json.dumps(row["answer"])


class Replayed(brief.BriefPlayer):
    """A BriefPlayer that gives the recorded replies and checks what it sees.

    A row may name the `goal` that its answer was moved to.  It counts where two points are equally near and the recording machine took the
    other one (terrain.hypot)."""

    def __init__(self, rows, role, seconds, arena_map, floor, **setting):
        floor.sent.update({tuple(float(v) for v in row["answer"]["go"]): tuple(row["goal"]) for row in rows if row.get("goal")})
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
    answers must be those of the record.  Added on 29 December 2026: until then a replay believed what a record said of them."""

    def __init__(self, rows, player):
        self.rows, self.player, self.seen = rows, player, Recorded(rows)

    def act(self, observation):
        self.seen.check(observation)
        recorded = self.rows[self.seen.turn]["answer"]
        self.seen.turn += 1
        answer = json.loads(json.dumps(self.player.act(observation)))
        if answer != recorded:
            raise Diverged(f"decision {self.seen.turn} at {observation['time']} s: the benchmark's own player answers {answer}, the record says {recorded}")
        return answer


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
        self.role, self.tokens = role, None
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
        self.tokens = said.get("tokens")
        return said.get("reply", "")

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
