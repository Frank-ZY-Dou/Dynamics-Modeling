#!/usr/bin/env python3
"""A sampling-based model predictive control (MPC) brain with a learned value function.  No language model; numpy only.

    python benchmark/play.py --match mpc,rules --player "mpc=command:python examples/mpc_brain.py" --seeds 8 --out runs/mpc

It uses only what every brain receives: the arena description in `system` and the observation of each turn.  Every 0.5 s:

  1. Sampling.  256 random goal positions, plus a few fixed candidates: the goal the fixed rules would choose and the
     goal chosen in the previous turn, among others.
  2. Rollout.  A simplified model of the robot under the shared driver simulates 2.5 s for every candidate, against two
     opponent models.  As chaser: an evader that follows the fixed rules' formula, and one that keeps its velocity.  As
     evader: a chaser that heads straight for this robot, and one that aims at its predicted position.
  3. Evaluation.  An ensemble of 21 small neural networks per role (the critic) predicts, from the start and end states
     of the rollouts, how many seconds the evader will remain free.  The chaser minimises this time, the evader
     maximises it, each with a penalty on the standard deviation of the ensemble.

The weights in mpc_brain.npz were trained by regression on recorded games in the 12 m Quad, mostly against the fixed rules,
which are also the opponent of the exam.  The final networks were trained without games on the exam's seeds, but many
training and tuning games began from the exam's eight starting positions."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

# Planner settings per role.  samples: random candidates per turn; keep, rules: bonus in seconds for the previous goal and
# for the fixed rules' goal; doubt: weight of the ensemble's standard deviation in the cost.
CHOICE = {"chaser": {"samples": 256, "keep": 0.15, "rules": 0.3, "doubt": 0.5},
          "evader": {"samples": 256, "keep": 0.15, "rules": 0.3, "doubt": 0.5}}
CELL, TAG = 0.5, 0.5                       # metres: a cell of the map; two pelvises this near touch
DT, SPAN = 0.25, 2.5                       # seconds: a step and the length of a roll-out
RUN, WALK = 1.4, 0.75                      # m/s of a robot under its driver, which lets it run only on a clear straight
RISE, FALL, TURN, TRIM = 0.6, 0.7, 1.4, 0.5             # seconds to gain and lose speed; rad/s of a big and a small turn
SECTORS = 24


class Arena:
    """The floor as a graph of 0.5 m cells, all ways between them, and what the driver does with a goal."""

    def __init__(self, told):
        rows = told["floor_map"]
        self.nx, self.ny = len(rows[0]), len(rows)
        self.x0, self.y1 = told["area"]["x"][0], told["area"]["y"][1]
        n = self.nx * self.ny
        ix, iy = np.meshgrid(np.arange(self.nx), np.arange(self.ny))
        self.xy = np.stack([self.x0 + CELL * (ix.ravel() + 0.5), self.y1 - CELL * (iy.ravel() + 0.5)], axis=1)
        self.free = np.array([c == "." for row in rows for c in row])
        ways, near = self._steps(told, n)
        for k in range(n):                                            # Floyd and Warshall, a row at a time
            np.minimum(ways, ways[:, k, None] + ways[None, k], out=ways)
        # the stretch of floor that holds most cells: elsewhere no robot stands for long
        size = np.isfinite(ways).sum(axis=1)
        self.nodes = np.flatnonzero(self.free & (size == size[self.free].max()))
        self.at = self.xy[self.nodes]
        self.snap = np.linalg.norm(self.xy[:, None] - self.at[None], axis=2).argmin(axis=1)          # a cell -> its node
        self.R = ways[np.ix_(self.nodes, self.nodes)]                 # metres of way between nodes
        self.gap = np.linalg.norm(self.at[:, None] - self.at[None], axis=2).astype(np.float32)
        self.room = near[self.nodes]
        self.ahead = self._ahead()
        self._driver(told)
        self.tables = [self._table(pace) for pace in (1.0, 1.2, 1.35)]

    def _steps(self, told, n):
        """Lengths of the steps between neighbouring cells, and how many of the cells around each are blocked."""
        # A gap narrower than a robot between two free cells does not show in the 0.5 m map; the structures' boxes do
        # show it.  Boxes are coarse (some hold free floor), so a side counts only where the map is blocked beside it.
        boxes = np.array([(*s["x"], *s["y"]) for s in told["structures"]], float).reshape(-1, 4)
        blocked = self.xy[~self.free]
        holds = [((b[0] < self.xy[:, 0]) & (self.xy[:, 0] < b[1]) & (b[2] < self.xy[:, 1]) & (self.xy[:, 1] < b[3])
                  & self.free).any() for b in boxes]

        def closed(a, b):
            for t in (0.3, 0.5, 0.7):
                p, sides = self.xy[a] * (1 - t) + self.xy[b] * t, 0
                for box, hollow in zip(boxes, holds):
                    q = np.array([min(max(p[0], box[0]), box[1]), min(max(p[1], box[2]), box[3])])
                    far = math.dist(p, q)
                    if far >= 0.28 or not len(blocked):
                        continue
                    beside = np.maximum(np.abs(blocked - q) - CELL / 2, 0.0)
                    if np.hypot(beside[:, 0], beside[:, 1]).min() > 0.15:
                        continue
                    if far == 0.0 and not hollow:                     # the step leads through a solid structure
                        return True
                    sides += 1
                if sides >= 2:
                    return True
            return False

        around = [[(j + dj) * self.nx + i + di for dj in (-1, 0, 1) for di in (-1, 0, 1)
                   if (di or dj) and 0 <= i + di < self.nx and 0 <= j + dj < self.ny]
                  for j in range(self.ny) for i in range(self.nx)]
        near = np.array([float(sum(not self.free[b] for b in cells)) for cells in around])
        ways = np.full((n, n), np.inf, np.float32)
        for a in range(n):
            ways[a, a] = 0.0
            for b in around[a]:
                if not (self.free[a] and self.free[b]) or closed(a, b):
                    continue
                corner = a % self.nx != b % self.nx and a // self.nx != b // self.nx
                if corner and not any(self.free[c] and not closed(a, c) and not closed(c, b) for c in
                                      (a // self.nx * self.nx + b % self.nx, b // self.nx * self.nx + a % self.nx)):
                    continue                                          # a step across a corner needs one way round it
                ways[a, b] = CELL * (math.hypot(1, 1) if corner else 1.0) * (1.0 + 0.03 * (near[a] + near[b]))
        return ways, near

    def _open(self, p):
        i, j = ((p[..., 0] - self.x0) / CELL).astype(int), ((self.y1 - p[..., 1]) / CELL).astype(int)
        inside = (p[..., 0] > self.x0) & (p[..., 1] < self.y1) & (i < self.nx) & (j < self.ny)
        return inside & self.free[np.clip(j, 0, self.ny - 1) * self.nx + np.clip(i, 0, self.nx - 1)]

    def _driver(self, told):
        """What the driver does with a goal, as the rules of the game tell it: where it looks, where it can run, and to
        where it moves a goal that is too near to an obstacle."""
        n, at = len(self.nodes), self.at
        sees = self.R <= 1.25 * self.gap + 0.1
        for t in np.linspace(0, 1, 14):
            sees &= self._open(at[:, None] * (1 - t) + at[None] * t)
        step, every = np.empty((n, n), int), np.arange(n)
        for a in range(n):
            ring = np.flatnonzero((self.R[a] <= 0.85) & (every != a))
            step[a] = ring[(self.R[a, ring][:, None] + self.R[ring]).argmin(axis=0)] if len(ring) else a
            step[a, a] = a
        self.look = step.copy()                                       # the farthest point in sight on the way, up to 2.5 m
        for a in range(n):
            here, go = step[a], np.ones(n, bool)
            for _ in range(5):
                here = step[here, every]
                go = go & sees[a, here] & (self.gap[a, here] <= 2.5)
                self.look[a] = np.where(go, here, self.look[a])
        self.straight = np.ones((n, SECTORS), bool)
        for k in range(SECTORS):
            way = np.array([math.cos(2 * math.pi * k / SECTORS), math.sin(2 * math.pi * k / SECTORS)])
            for far in (0.5, 0.9, 1.2, 1.5):
                self.straight[:, k] &= self._open(at + far * way)
        blocked, good = self.xy[~self.free], np.ones(n, bool)
        high = np.zeros(len(blocked), bool)
        for s in told["structures"]:
            if s["top"] > 0.9:
                high |= ((s["x"][0] - 0.25 < blocked[:, 0]) & (blocked[:, 0] < s["x"][1] + 0.25)
                         & (s["y"][0] - 0.25 < blocked[:, 1]) & (blocked[:, 1] < s["y"][1] + 0.25))
        if len(blocked):
            beside = np.maximum(np.abs(at[:, None] - blocked[None]) - CELL / 2, 0.0)
            far = np.hypot(beside[..., 0], beside[..., 1])
            good = (far.min(axis=1) > 0.2) & (np.where(high[None], far, 9.0).min(axis=1) > 0.45)
        self.good = good if good.any() else np.ones(n, bool)
        cells = np.flatnonzero(self.good)
        self.moved = cells[self.gap[:, cells].argmin(axis=1)]         # a node -> where the driver takes a goal there

    def _ahead(self, reach=1.1):
        """ahead[a, g]: the node about `reach` metres along the way from a to g."""
        out = np.empty(self.R.shape, np.int32)
        for a, row in enumerate(self.R):
            ring = np.flatnonzero(row <= reach)
            slack = row[ring][:, None] + self.R[ring] - row[None]     # 0 on the way
            out[a] = ring[np.argmin(slack * 20 - row[ring][:, None], axis=0)]
        return out

    def _table(self, pace, tick=1.5, span=30.0):
        """T[chaser, evader]: seconds to the tag if both play their best with simple motion, the chaser at `pace` and the
        evader at 1 m/s; backward induction over the length of a chase."""
        def moves(pace):
            sets = [np.flatnonzero(row <= pace * tick + 0.05) for row in self.R]
            wide = max(map(len, sets))
            return np.stack([np.concatenate([s, np.full(wide - len(s), s[0])]) for s in sets])
        cs, es, tag = moves(pace), moves(1.0), (self.gap < TAG + 0.1) & (self.R < 1.2)
        T = np.zeros(self.R.shape, np.float32)
        for _ in range(int(span / tick)):
            T[tag] = 0.0
            W, V = np.full_like(T, np.inf), np.zeros_like(T)
            for k in range(cs.shape[1]):
                np.minimum(W, T[cs[:, k]], out=W)
            for k in range(es.shape[1]):
                np.maximum(V, W[:, es[:, k]], out=V)
            T = V + tick
        T[tag] = 0.0
        return T

    def index(self, p):
        i = np.clip(((p[..., 0] - self.x0) / CELL).astype(int), 0, self.nx - 1)
        j = np.clip(((self.y1 - p[..., 1]) / CELL).astype(int), 0, self.ny - 1)
        return self.snap[j * self.nx + i]

    def goal(self, p):
        """Where the driver takes goals p."""
        k = self.index(p)
        return np.where(self.good[k][..., None], p, self.at[self.moved[k]])

    def drive(self, P, H, V, goal):
        """One step of robots at P with headings H and speeds V: turn, walk, and run where the way is straight and clear."""
        a, g = self.index(P), self.index(goal)
        rest = np.linalg.norm(goal - P, axis=1)
        eye = self.look[a, g]
        d = np.where(((eye == g) | (rest < 1.0))[:, None], goal, self.at[eye]) - P
        err = (np.arctan2(d[:, 1], d[:, 0]) - H + np.pi) % (2 * np.pi) - np.pi
        off, stop = np.abs(err), rest < 0.3
        sector = np.round(H * SECTORS / (2 * np.pi)).astype(int) % SECTORS
        run = (off < 0.5) & (np.linalg.norm(d, axis=1) > 1.2) & self.straight[a, sector]
        want = np.where(stop, 0.0, np.where(run, RUN, WALK))
        rate = np.where(stop, 0.0, np.where(off > 0.65, TURN, TRIM)) * DT
        H = H + np.clip(err, -rate, rate)
        V = V + (want - V) * np.where(want > V, DT / RISE, DT / FALL)
        return P + (V * DT)[:, None] * np.stack([np.cos(H), np.sin(H)], 1), H, V

    def refuge(self, a, b, kept):
        """Where the fixed rules' evader at b flees from a chaser at a; `kept` is the node it fled to so far, or -1."""
        his, own = self.R[a], self.R[b]
        worth = np.minimum(his - own, 3.0) + 0.35 * np.minimum(his, 10.0) - 0.15 * np.minimum(own, 20.0)
        worth = np.where(self.good[None], worth, -np.inf)
        best, k, old = worth.argmax(1), np.arange(len(a)), np.maximum(kept, 0)
        stale = (own[k, old] < 0.6) | (his[k, old] - own[k, old] < 0.5)
        return np.where((kept >= 0) & ~stale & (worth[k, best] < worth[k, old] + 0.8), old, best)


def describe(A, CP, CH, CV, EP, EH, EV):
    """A chaser and an evader (places, headings, speeds) in numbers for the critic."""
    c, e = A.index(CP), A.index(EP)
    own = A.R[e]
    lead = A.R[c] - own
    F = [T[c, e] for T in A.tables]
    F += [np.minimum(A.R[c, e], 25), np.linalg.norm(CP - EP, axis=1), (lead > 0.5).mean(1), ((lead > 0.5) & (own < 6)).mean(1),
          np.where(own < 8, np.minimum(lead, 8), -9).max(1), A.room[c], A.room[e]]
    for i, j, X, h, v in ((c, e, CP, CH, CV), (e, c, EP, EH, EV)):
        d = A.at[A.ahead[i, j]] - X
        w = np.arctan2(d[:, 1], d[:, 0]) - h
        F += [np.cos(w), np.sin(w), v, v * np.cos(w), np.cos(h), np.sin(h), X[:, 0], X[:, 1]]
    return F


def look_ahead(A, chasing, me, other, drift, kept, goal, left):
    """Roll out going to each of the K goals, against both models of the other, and describe start and ends: [K, features].
    me, other: places [K, 2], headings, speeds.  drift: the other's velocity.  kept: the refuge of the rules' evader."""
    K, goal = len(goal), A.goal(goal)
    b, d, q = A.index(goal), goal - me[0], goal - other[0]
    off = np.arctan2(d[:, 1], d[:, 0]) - me[1]
    pair = (lambda mine, its: mine + its) if chasing else (lambda mine, its: its + mine)
    F = [left, np.minimum(A.R[A.index(me[0]), b], 25), np.linalg.norm(d, axis=1), np.cos(off), np.sin(off),
         np.linalg.norm(q, axis=1), np.minimum(A.R[A.index(other[0]), b], 25)] + describe(A, *pair(me, other))
    for model in (0, 1):
        (P, H, V), (Q, QH, QV) = me, other
        state, caught, least = kept.copy(), np.full(K, SPAN), np.full(K, 9.0)
        for s in range(int(SPAN / DT)):
            if not chasing:
                aim = P if model == 0 else P + V[:, None] * np.stack([np.cos(H), np.sin(H)], 1)
            elif model == 1:
                aim = Q + 1.5 * drift
            else:
                if s % 2 == 0:
                    state = A.refuge(A.index(P), A.index(Q), state)
                aim = A.at[state]
            P0, Q0 = P, Q
            Q, QH, QV = A.drive(Q, QH, QV, A.goal(aim))
            P, H, V = A.drive(P, H, V, goal)
            gap, move = P0 - Q0, (P - P0) - (Q - Q0)                  # the least gap on the way, not only at its end
            u = np.clip(-(gap * move).sum(1) / ((move * move).sum(1) + 1e-9), 0, 1)
            gap = np.linalg.norm(gap + u[:, None] * move, axis=1)
            least = np.minimum(least, gap)
            caught = np.where((gap < TAG) & (caught >= SPAN), s * DT, caught)
        F += [caught, least] + describe(A, *pair((P, H, V), (Q, QH, QV)))
    return np.stack(F, 1).astype(np.float32)


class Critic:
    """An ensemble of small networks: the seconds that the evader will stay free, for every row of features."""

    def __init__(self, file, role):
        with np.load(file) as z:
            self.nets = [[z[f"{role}_{m}_{name}"] for name in ("mean", "scale", "w0", "b0", "w1", "b1", "w2", "b2")]
                         for m in range(int(z[role + "_members"]))]

    def __call__(self, F):
        out = []
        for mean, scale, w0, b0, w1, b1, w2, b2 in self.nets:
            x = np.clip((F - mean) / scale, -6, 6)
            x = np.maximum(x @ w0 + b0, 0)
            x = np.maximum(x @ w1 + b1, 0)
            out.append((x @ w2 + b2)[:, 0])
        return np.stack(out)


class Brain:
    def __init__(self, system, role):
        self.chasing, self.choice = role == "chaser", CHOICE[role]
        start = system.index("The arena (fixed for the whole chase):")
        self.arena = Arena(json.loads(system[system.index("{", start):]))
        self.critic = Critic(Path(__file__).with_suffix(".npz"), role)
        self.fled = np.array([-1])                                    # where the fixed rules' evader would be fleeing to
        self.before = self.last = self.rng = None                     # the other's last place; our last goal

    def sample(self, P, Q, a, b, drift):
        """Places to go to.  The first is what the fixed rules would do, the last is the goal we have."""
        A, rng, n = self.arena, self.rng, self.choice["samples"]
        within = np.flatnonzero((A.R[a[0]] < 9) & A.good)
        if not len(within):
            within = np.flatnonzero(A.good)
        places = A.at[rng.choice(within, n)] + rng.uniform(-0.2, 0.2, (n, 2))
        if self.chasing:
            u = (Q - P) / (np.linalg.norm(Q - P) + 1e-6)
            fixed = np.array([Q, Q + 0.5 * drift, Q + drift, Q + 1.5 * drift, Q + 0.5 * drift + 0.8 * u, Q + 1.3 * u,
                              A.at[self.fled[0]]])
            places[: n // 3] = Q + rng.uniform(0, 2, n // 3)[:, None] * drift + rng.normal(0, 0.8, (n // 3, 2))
        else:                                                         # and the best places near by the value tables
            best = [np.where(A.R[a[0]] < r, T[b[0]] + 0.35 * np.minimum(A.R[b[0]], 15), -9).argmax()
                    for T in A.tables for r in (2.0, 4.0)]
            fixed = np.array([A.at[self.fled[0]], P, *A.at[best]])
        return np.concatenate([fixed, places] + ([self.last[None]] if self.last is not None else []))

    def act(self, seen):
        A, me, other = self.arena, seen["me"], seen["other"]
        P, Q = np.array([me["x"], me["y"]]), np.array([other["x"], other["y"]])
        if self.rng is None:                                          # the same game gives the same answers
            self.rng = np.random.default_rng([0, *(int(abs(v) * 100) for v in (*P, *Q, me["heading"], other["heading"]))])
        drift = np.zeros(2) if self.before is None else (Q - self.before) / 0.5
        self.before = Q
        a, b = A.index(P[None]), A.index(Q[None])
        self.fled = A.refuge(*((a, b) if self.chasing else (b, a)), self.fled)
        goals = self.sample(P, Q, a, b, drift)
        K = len(goals)
        state = [(np.tile(X, (K, 1)), np.full(K, math.radians(x["heading"])), np.full(K, float(x["speed"])))
                 for X, x in ((P, me), (Q, other))]
        says = self.critic(look_ahead(A, self.chasing, *state, np.tile(drift, (K, 1)), np.repeat(self.fled, K), goals,
                                      np.full(K, float(seen["time_left"]))))
        cost = says if self.chasing else -says
        cost = cost.mean(0) + self.choice["doubt"] * cost.std(0)
        cost[0] -= self.choice["rules"]
        if self.last is not None:
            cost[-1] -= self.choice["keep"]
        self.last = goals[int(cost.argmin())]
        return {"go": [round(float(v), 2) for v in self.last]}


def main():
    brain, before = None, 0.0
    for line in sys.stdin:
        turn = json.loads(line)
        brain = brain or Brain(turn["system"], turn["role"])
        reply = json.dumps(brain.act(json.loads(turn["messages"][-1]["content"])))
        spent = time.process_time()                                    # of all threads, since the program began: what was got ready before the
        print(json.dumps({"reply": reply, "tokens": 0, "seconds": round(spent - before, 3)}), flush=True)      # first question counts with its answer
        before = spent


if __name__ == "__main__":
    main()
