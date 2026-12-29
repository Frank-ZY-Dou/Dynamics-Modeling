#!/usr/bin/env python3
"""A sampling-based model predictive control (MPC) brain that works from the arena's map, with a learned value function.  Numpy only.

    python benchmark/play.py --match mpcmap,rules --player "mpcmap=command:python examples/mpc_map_brain.py" --seeds 8 --out runs/mpcmap

It builds on mpc_brain.py and takes the arena graph and the sampling of goals from it.  Every 0.5 s:

  1. Sampling.  256 random goal positions, plus a few fixed candidates, as in mpc_brain.py.
  2. Rollout.  For every candidate both robots are simulated for 2.5 s in steps of 0.5 s.  A small neural network corrects
     the simple model of the driver that mpc_brain.py uses.  A close approach counts as a tag with a probability, since
     the error of a prediction grows with its length.
  3. Opponent models.  Every candidate is played against two models of the other robot.  A model weighs more, the better
     it has predicted the other's moves in this game.
  4. Evaluation.  After 1.0, 1.5 and 2.5 s the seconds that the evader will still stay free are estimated twice: by a table,
     as if both played their best, and by an ensemble of 8 networks per role.  The value of a candidate is the mean of the two,
     and the mean over the three times.

The table is the value of the pursuit-evasion game on the floor map that every brain is given, computed once at the start
of a game by value iteration.  The networks in mpc_map_brain.npz were fitted by regression to recorded games in six arenas
(quad12, quad8, wct2021, kabaddi, khokho, rmua2022).  Their inputs are relative to the robots: no arena, no position."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

import mpc_brain
from mpc_brain import CELL, RUN, SECTORS, TAG, WALK

PACES = (1.2, 1.35)                        # the chaser's pace in the tables, the evader's being 1; the value is their mean
TICK, LONGEST = 1.5, 30.0                  # seconds: a step of the value iteration, and the length of a chase
STEP, ENDS = 0.5, (2, 3, 5)                # seconds of a step of the rollout, and the steps after which it is evaluated
LEARNED = 0.5                              # the share of the networks in the value of a state; the rest is the table's
NEAR = 0.05                                # seconds a second of way between the robots counts for, where the table is level
HALF_TURN, FLEE_TURN = 2.24, 1.12          # seconds lost by a chaser that faces away from its way, an evader that faces the chaser
BLUR = (0.06, 0.05)                        # metres: the width of the tag probability at once, and what every step adds
MODELS = {"chaser": ("rules", "straight"), "evader": ("straight", "intercept")}             # of the other robot, for our role
MEMORY, FLOOR = 0.85, 0.15                 # of the models' weights: what a turn keeps of the past, and the part shared evenly
RAYS = (0, 2, 4, 6, 9, 12, 15, 18, 20, 22)                      # directions, in 24ths of a turn, in which the motion model sees


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def unit(angle):
    return np.stack([np.cos(angle), np.sin(angle)], axis=-1)


def least_gap(P0, P, Q0, Q):
    """The least distance of two robots that move straight from P0 to P and from Q0 to Q, and when, as a share of the step."""
    gap, move = P0 - Q0, (P - P0) - (Q - Q0)
    u = np.clip(-(gap * move).sum(1) / ((move * move).sum(1) + 1e-9), 0, 1)
    return np.linalg.norm(gap + u[:, None] * move, axis=1), u


def connected(told, places):
    """The arena description with all places, where robots are seen to stand, on one connected part of the floor.
    A passage that falls between two cells is closed in the 0.5 m map.  The blocked cells that touch both parts are opened."""
    told = json.loads(json.dumps(told))
    for _ in range(4):
        floor = mpc_brain.Arena.__new__(mpc_brain.Arena)
        rows = told["floor_map"]
        floor.nx, floor.ny = len(rows[0]), len(rows)
        floor.x0, floor.y1 = told["area"]["x"][0], told["area"]["y"][1]
        ix, iy = np.meshgrid(np.arange(floor.nx), np.arange(floor.ny))
        floor.xy = np.stack([floor.x0 + CELL * (ix.ravel() + 0.5), floor.y1 - CELL * (iy.ravel() + 0.5)], axis=1)
        floor.free = np.array([c == "." for row in rows for c in row])
        ways = floor._steps(told, len(floor.xy))[0]
        part, parts = np.full(len(ways), -1), 0
        for start in np.flatnonzero(floor.free):
            if part[start] < 0:
                part[start], todo = parts, [start]
                while todo:
                    for b in np.flatnonzero(np.isfinite(ways[todo.pop()])):
                        if part[b] < 0:
                            part[b] = parts
                            todo.append(b)
                parts += 1
        main, cells = np.bincount(part[part >= 0]).argmax(), np.flatnonzero(floor.free)
        others = [part[cells[np.linalg.norm(floor.xy[cells] - p, axis=1).argmin()]] for p in places]
        others = [k for k in others if k != main]
        if not others:
            break
        grid = np.pad(part.reshape(floor.ny, floor.nx), 1, constant_values=-1)
        beside = [(grid[:-2, 1:-1] == k) | (grid[2:, 1:-1] == k) | (grid[1:-1, :-2] == k) | (grid[1:-1, 2:] == k)
                  for k in (main, others[0])]
        door = (grid[1:-1, 1:-1] < 0) & beside[0] & beside[1]
        if not door.any():
            break
        told["floor_map"] = ["".join("." if door[j, i] else c for i, c in enumerate(row)) for j, row in enumerate(rows)]
    return told


class Arena(mpc_brain.Arena):
    """The arena of the MPC brain, with ways in seconds, the value of the game, and free distances around every node."""

    def __init__(self, told):
        super().__init__(told)
        self.node_of = np.full(self.nx * self.ny, -1)
        self.node_of[self.nodes] = np.arange(len(self.nodes))
        way = self.at[None] - self.at[:, None]
        sector = np.round(np.arctan2(way[..., 1], way[..., 0]).astype(np.float32) * SECTORS / (2 * np.pi)).astype(int) % SECTORS
        clear = np.take_along_axis(self.straight, sector, 1)          # the robot can run from the one place towards the other
        speed = np.where(clear & clear.T, RUN, WALK)
        time = np.where((self.gap < 0.75) & (self.R < 0.95), self.R / speed, np.inf).astype(np.float32)
        np.fill_diagonal(time, 0.0)
        for k in range(len(time)):                                    # Floyd and Warshall, a row at a time
            np.minimum(time, time[:, k, None] + time[None, k], out=time)
        self.time = np.minimum(time, 60.0)                            # seconds of way between nodes
        self.value = np.mean([self._game(pace) for pace in PACES], axis=0)
        self.rays, clear = np.zeros((len(self.at), 24), np.float32), np.ones((len(self.at), 24), bool)
        for far in np.arange(0.25, 3.01, 0.25):                       # metres of free floor in 24 directions
            clear &= self._open(self.at[:, None] + far * unit(2 * np.pi * np.arange(24) / 24)[None])
            self.rays[clear] = far

    def _game(self, pace):
        """T[chaser, evader]: seconds to the tag if both play their best, by backward induction over the length of a chase."""
        def moves(pace):
            sets = [np.flatnonzero(row <= pace * TICK + 0.05) for row in self.time]
            wide = max(map(len, sets))
            return np.stack([np.concatenate([s, np.full(wide - len(s), k)]) for k, s in enumerate(sets)])
        chaser, evader, tag = moves(pace), moves(1.0), (self.gap < TAG + 0.1) & (self.R < 1.2)
        T = np.zeros(self.time.shape, np.float32)
        for _ in range(int(LONGEST / TICK)):
            T[tag] = 0.0
            least, most = np.full_like(T, np.inf), np.zeros_like(T)
            for k in range(chaser.shape[1]):
                np.minimum(least, T[chaser[:, k]], out=least)
            for k in range(evader.shape[1]):
                np.maximum(most, least[:, evader[:, k]], out=most)
            T = most + TICK
        T[tag] = 0.0
        return np.minimum(T, LONGEST)

    def around(self, P):
        """The four nodes around each place and their weights, for the interpolation of a table; no weight off the floor."""
        x, y = (P[:, 0] - self.x0) / CELL - 0.5, (self.y1 - P[:, 1]) / CELL - 0.5
        i, j = np.floor(x).astype(int), np.floor(y).astype(int)
        nodes, weights = [], []
        for right in (0, 1):
            for down in (0, 1):
                a, b = i + right, j + down
                k = self.node_of[np.clip(b, 0, self.ny - 1) * self.nx + np.clip(a, 0, self.nx - 1)]
                floor = (a >= 0) & (a < self.nx) & (b >= 0) & (b < self.ny) & (k >= 0)
                share = (x - i if right else 1 - (x - i)) * (y - j if down else 1 - (y - j))
                nodes.append(np.where(floor, k, 0))
                weights.append(np.where(floor, share, 0.0))
        nodes, weights = np.stack(nodes, -1), np.stack(weights, -1)
        lost = weights.sum(-1) < 1e-3                                 # no floor around: the nearest node counts alone
        nodes[lost, 0], weights[lost, 0] = self.index(P)[lost], 1.0
        return nodes, (weights / weights.sum(-1, keepdims=True)).astype(np.float32)

    def between(self, table, chaser, evader):
        """A table of (chaser, evader) read between the nodes."""
        (a, u), (b, v) = chaser, evader
        out = np.zeros(len(a), np.float32)
        for i in range(4):
            for j in range(4):
                out += u[:, i] * v[:, j] * table[a[:, i], b[:, j]]
        return out

    def facing(self, a, b, P, H):
        """The cosine between the heading H of a robot at P, node a, and its way to node b: 1 if it need not turn."""
        d = self.at[self.ahead[a, b]] - P
        return np.cos(np.arctan2(d[:, 1], d[:, 0]) - H)


class Motion:
    """Where robots will be half a second from now: the driver model of mpc_brain.py, corrected by a small network."""

    def __init__(self, file):
        with np.load(file) as z:
            self.mean, self.scale, *self.layers = [z[k] for k in ("mean", "scale", "w0", "b0", "w1", "b1", "w2", "b2")]

    def __call__(self, A, P, H, V, W, goal):
        """Robots at P with headings H, speeds V, that turned by W in the last half second, on their way to goal."""
        a, g = A.index(P), A.index(goal)
        rest = np.linalg.norm(goal - P, axis=1)
        eye = A.look[a, g]                                            # the point the driver heads for, and the one after it
        first = np.where(((eye == g) | (rest < 1.0))[:, None], goal, A.at[eye]) - P
        second = np.where((eye == g)[:, None], goal, A.at[A.look[eye, g]]) - P
        b, b2 = [np.arctan2(d[:, 1], d[:, 0]) - H for d in (first, second)]
        r, r2 = [np.linalg.norm(d, axis=1) for d in (first, second)]
        q, h, v = A.drive(*A.drive(P, H, V, goal), goal)
        cos, sin, move = np.cos(H), np.sin(H), q - P
        k = np.round(H * 24 / (2 * np.pi)).astype(int)
        x = [np.cos(b), np.sin(b), wrap(b), np.minimum(r, 3), np.cos(b2), np.sin(b2), np.minimum(r2, 5), np.minimum(rest, 3),
             (rest < 0.3) * 1.0, (rest < 1.0) * 1.0, V, W, W * V, A.room[a] / 8, A.room[g] / 8]
        x += [A.rays[a, (k + j) % 24] for j in RAYS]
        x += [move[:, 0] * cos + move[:, 1] * sin, -move[:, 0] * sin + move[:, 1] * cos, wrap(h - H), v]
        w0, b0, w1, b1, w2, b2 = self.layers
        x = np.clip((np.stack(x, 1).astype(np.float32) - self.mean) / self.scale, -5, 5)
        x = np.maximum(np.maximum(x @ w0 + b0, 0) @ w1 + b1, 0) @ w2 + b2                       # what the driver model misses
        q = q + np.stack([x[:, 0] * cos - x[:, 1] * sin, x[:, 0] * sin + x[:, 1] * cos], 1)
        turn = wrap(h - H) + x[:, 2]
        q = np.where(A._open(q)[:, None], q, P + 0.5 * (q - P))       # a step into a blocked cell ends half way
        return q, H + turn, np.clip(v + x[:, 3], 0, 2.2), turn


class Value:
    """How many seconds the evader will still stay free: an ensemble of networks, fitted to what became of recorded games."""

    def __init__(self, file, role):
        with np.load(file) as z:
            self.mean, self.scale, *self.layers = [z[f"{role}_{k}"] for k in ("mean", "scale", "w0", "b0", "w1", "b1", "w2", "b2")]

    def __call__(self, A, chaser, evader, left):
        """Chasers and evaders as places, headings, speeds and turns; `left`: seconds left of the chase."""
        w0, b0, w1, b1, w2, b2 = self.layers                          # each with the networks of the ensemble along its first axis
        x = np.clip((self.describe(A, chaser, evader, left) - self.mean) / self.scale, -5, 5)[None]
        x = (np.maximum(np.maximum(x @ w0 + b0, 0) @ w1 + b1, 0) @ w2 + b2)[..., 0]
        return (left / (1 + np.exp(-np.clip(x, -20, 20)))).mean(axis=0)

    def describe(self, A, chaser, evader, left):
        """The 51 inputs of the networks, from both kinds of tables (A.tables are those of mpc_brain.py), ways and headings."""
        (P, H, V, W), (Q, QH, QV, QW) = chaser, evader
        left, K = left.astype(np.float32), np.arange(len(P))
        c, e, at_c, at_e = A.index(P), A.index(Q), A.around(P), A.around(Q)
        smooth = [A.between(T, at_c, at_e) for T in (A.value, *A.tables, np.minimum(A.time, 30))]
        value, way = smooth[0], np.minimum(smooth[-1], 20)
        gap, metres = np.linalg.norm(P - Q, axis=1), np.minimum(A.R[c, e], 25)
        x = [left / 10, np.minimum(value, left) / 10, *(v / 10 for v in smooth[:-1]), A.value[c, e] / 10, way / 5, np.exp(-way / 1.5),
             np.minimum(gap, 8) / 4, np.exp(-gap), metres / 8, np.minimum(metres / (gap + 0.3), 4), A.room[c] / 8, A.room[e] / 8]
        # Where the evader can go: the places it reaches before the chaser, and by how much.
        his, own, good = A.time[c], A.time[e], A.good[None]
        lead = his - own
        x += [((lead > 0.5) & good).mean(1), ((lead > 0.5) & (own < 4) & good).sum(1) / 40, ((lead > 1.5) & (own < 6) & good).sum(1) / 60]
        x += [np.where((own < near) & good, np.minimum(lead, 6), -6).max(1) / 3 for near in (6, 3)]
        # In how many of eight directions there is such a place, not far away and without a detour.
        d = A.at[None] - Q[:, None]
        far = np.hypot(d[..., 0], d[..., 1])
        eighth = np.floor((np.arctan2(d[..., 1], d[..., 0]) % (2 * np.pi)) * 8 / (2 * np.pi)).astype(int) % 8
        who, where = np.nonzero((lead > 0.4) & (own > 1.5) & (own < 3.5) & (own * 1.4 < far * 1.8 + 0.6) & good)
        ways = np.zeros((len(P), 8), np.float32)
        ways[who, eighth[who, where]] = 1
        x.append(ways.sum(1) / 8)
        # The best place within 2.5 s of way by the table, for each of the two, and what it gains.
        flee = np.where((own <= 2.5) & good, A.value[c] + 0.1 * np.minimum(his, 20), -9)
        hunt = np.where(his <= 2.5, A.value[:, e].T + 0.1 * np.minimum(A.time[:, e].T, 20), 99)
        flee_to, hunt_to = flee.argmax(1), hunt.argmin(1)
        x += [(flee[K, flee_to] - A.value[c, e]) / 5, (hunt[K, hunt_to] - A.value[c, e]) / 5]
        # How each robot faces its way to the other, the other, and its best place; its speed; the free floor around it.
        for X, h, v, w, a, b, other, best in ((P, H, V, W, c, e, Q, hunt_to), (Q, QH, QV, QW, e, c, P, flee_to)):
            d = [to - X for to in (A.at[A.ahead[a, b]], other, A.at[best])]
            turns = [np.arctan2(u[:, 1], u[:, 0]) - h for u in d]
            faces = [np.cos(t) for t in turns]
            for t, f in zip(turns, faces):
                x += [f, np.abs(np.sin(t))]
            k = np.round(h * 24 / (2 * np.pi)).astype(int)
            ray = [A.rays[a, (k + j) % 24] for j in (0, 3, -3, 6, -6)]
            x += [v, v * faces[0], v * faces[1], np.minimum(np.abs(w), 2), ray[0] / 3, (ray[1] + ray[2]) / 6, (ray[3] + ray[4]) / 6,
                  A.rays[a].mean(1) / 3]
        return np.stack(x, 1).astype(np.float32)


class Brain(mpc_brain.Brain):
    def __init__(self, system, role):
        self.chasing, self.choice, self.models = role == "chaser", mpc_brain.CHOICE[role], MODELS[role]
        start = system.index("The arena (fixed for the whole chase):")
        self.told, self.arena = json.loads(system[system.index("{", start):]), None
        self.motion = Motion(Path(__file__).with_suffix(".npz"))
        self.learned = Value(Path(__file__).with_suffix(".npz"), role)
        self.fled = np.array([-1])                                    # where the fixed rules' evader would be fleeing to
        self.before = self.last = self.rng = None                     # the other's last place; our last goal
        self.seen, self.turned = None, (0.0, 0.0)                     # the last turn; how far both robots turned in it
        self.score = np.zeros(len(self.models))                       # log-likelihood of the models of the other

    def aim(self, model, me, other, drift, state):
        """Where the other robot goes by one of the models, and the refuge that the fixed rules' evader keeps."""
        A, (P, H, V), (Q, _, _) = self.arena, me[:3], other[:3]
        if model == "rules":                                          # an evader that follows the fixed rules' formula
            state = A.refuge(A.index(P), A.index(Q), state)
            return A.at[state], state
        if self.chasing:                                              # an evader that keeps its velocity
            return Q + 1.5 * drift, state
        return (P if model == "straight" else P + V[:, None] * unit(H)), state

    def evaluate(self, me, other, time, left):
        """Seconds that the evader stays free from now on, if the robots stand like this `time` seconds after now."""
        A, (P, H), (Q, QH) = self.arena, me[:2], other[:2]
        p, q = A.index(P), A.index(Q)
        c, e = (p, q) if self.chasing else (q, p)
        near = NEAR * np.minimum(A.time[c, e], 20)
        if self.chasing:
            turns = HALF_TURN * (1 - A.facing(c, e, P, H)) / 2 - FLEE_TURN * (1 + A.facing(e, c, Q, QH)) / 2
            table = np.minimum(time + A.value[c, e] + near + turns, left + NEAR * 20)
        else:
            table = np.minimum(time + A.value[c, e], left) + near
        rest = np.full(len(P), max(left - time, 0.1))
        learned = min(time, left) + self.learned(A, *((me, other) if self.chasing else (other, me)), rest)
        return (1 - LEARNED) * table + LEARNED * learned

    def rollout(self, model, me, other, drift, goals, left):
        """Seconds that the evader stays free for each of the K goals, if the other robot follows the model."""
        A, K, values = self.arena, len(goals), []
        me, other = [(np.tile(X, (K, 1)), *(np.full(K, x) for x in rest)) for X, *rest in (me, other)]
        goal, drift, state = A.goal(goals), np.tile(drift, (K, 1)), np.repeat(self.fled, K)
        tagged, sooner = np.zeros(K), np.zeros(K)                     # probability of a tag so far; its time, weighted by it
        for s in range(max(ENDS)):
            aim, state = self.aim(model, me, other, drift, state)
            P0, Q0 = me[0], other[0]
            other, me = self.motion(A, *other, A.goal(aim)), self.motion(A, *me, goal)
            gap, u = least_gap(P0, me[0], Q0, other[0])
            chance = 1 / (1 + np.exp(np.clip((gap - TAG) / (BLUR[0] + BLUR[1] * s), -30, 30)))
            more = np.maximum(chance - tagged, 0)
            sooner, tagged = sooner + more * (s + u) * STEP, tagged + more
            if s + 1 in ENDS:
                values.append(sooner + (1 - tagged) * self.evaluate(me, other, (s + 1) * STEP, left))
        return np.mean(values, axis=0)

    def learn(self, other):
        """Score every model of the other robot by its prediction of the move just seen."""
        me, was, drift, state = self.seen
        me, was = [(X[None], *(np.array([x]) for x in rest)) for X, *rest in (me, was)]
        for i, model in enumerate(self.models):
            aim, _ = self.aim(model, me, was, drift[None], state)
            P, H, _, _ = self.motion(self.arena, *was, self.arena.goal(aim))
            miss, turn = np.linalg.norm(P[0] - other[0]), abs(wrap(H[0] - other[1]))
            self.score[i] = MEMORY * self.score[i] - 0.5 * ((miss / 0.2) ** 2 + (turn / 0.5) ** 2)

    def act(self, seen):
        P, Q = [np.array([seen[k]["x"], seen[k]["y"]]) for k in ("me", "other")]
        H, QH = [math.radians(seen[k]["heading"]) for k in ("me", "other")]
        if self.arena is None:                                        # the first turn shows where the robots stand
            self.arena = Arena(connected(self.told, [P, Q]))
            self.rng = np.random.default_rng([0, *(int(abs(v) * 100) for v in (*P, *Q, seen["me"]["heading"], seen["other"]["heading"]))])
        A, drift = self.arena, np.zeros(2) if self.before is None else (Q - self.before) / STEP
        self.before = Q
        if self.seen is not None:
            self.turned = (wrap(H - self.seen[0][1]), wrap(QH - self.seen[1][1]))
        me, other = [(X, h, float(seen[k]["speed"]), w) for X, h, k, w in zip((P, Q), (H, QH), ("me", "other"), self.turned)]
        if self.seen is not None:
            self.learn(other)
        a, b = A.index(P[None]), A.index(Q[None])
        self.fled = A.refuge(*((a, b) if self.chasing else (b, a)), self.fled)
        self.seen = me, other, drift, self.fled.copy()
        goals = self.sample(P, Q, a, b, drift)
        weight = np.exp(self.score - self.score.max())
        weight = (1 - FLOOR) * weight / weight.sum() + FLOOR / len(weight)
        free = sum(w * self.rollout(m, me, other, drift, goals, float(seen["time_left"])) for w, m in zip(weight, self.models))
        cost = free if self.chasing else -free
        cost[0] -= self.choice["rules"]
        if self.last is not None:
            cost[-1] -= self.choice["keep"]
        self.last = goals[int(cost.argmin())]
        return {"go": [round(float(v), 2) for v in self.last]}


def main():
    brain = None
    for line in sys.stdin:
        turn = json.loads(line)
        brain = brain or Brain(turn["system"], turn["role"])           # its networks: to get ready costs nothing, for anybody (docs/SCORING.md); its tables hang on where the robots stand
        began = time.process_time()                                    # of all threads
        reply = json.dumps(brain.act(json.loads(turn["messages"][-1]["content"])))
        print(json.dumps({"reply": reply, "tokens": 0, "seconds": round(time.process_time() - began, 3)}), flush=True)


if __name__ == "__main__":
    main()
