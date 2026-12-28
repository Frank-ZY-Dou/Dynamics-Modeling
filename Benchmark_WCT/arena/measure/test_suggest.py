"""Run from Benchmark_WCT with python arena/measure/test_suggest.py."""

import json
import random
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import evaluate_suggestions as evaluation
import suggest
import views


class Suggestions(unittest.TestCase):
    def test_updates(self):
        """Check each choice and gain against refitting the linear system."""
        rng = np.random.default_rng(19)
        rows = rng.normal(size=(12, 5))
        normal = rows.T @ rows
        jac = rng.normal(size=(8, 2, 5))
        scale = np.array([0, 0, .2, .2, .2])  # the first two names are camera parameters

        def variance(a):
            return np.diag(np.linalg.inv(a)) @ (scale ** 2)

        initial = variance(normal)
        left = set(range(len(jac)))
        for index, gain in suggest.choose(np.linalg.inv(normal), jac, scale, 12):
            after = {i: normal + jac[i].T @ jac[i] for i in left}
            self.assertEqual(index, min(left, key=lambda i: variance(after[i])))
            self.assertAlmostEqual(gain, (variance(normal) - variance(after[index])) / initial)
            normal = after[index]
            left.remove(index)
        self.assertFalse(left)

    def test_projection(self):
        """A point is proposed once, in bounds, in a different fitting picture."""
        for path in sorted(Path(__file__).parent.glob("*_readings.py")):
            with self.subTest(arena=path.stem):
                data = views.load(path)
                values = json.loads(path.with_suffix(".fit.json").read_text())["values"]
                pool = suggest.candidates(data, data.READINGS, values)
                measured = {tuple(r[:-2]) for r in data.READINGS}
                known = {key[1:] for key in measured}
                check = {r[0] for r in getattr(data, "CHECKS", [])}
                self.assertEqual(len(pool), len({r[:-2] for r in pool}))
                for row in pool:
                    p, u, v = row[0], row[-2], row[-1]
                    self.assertNotIn(p, check)
                    self.assertNotIn(row[:-2], measured)
                    self.assertNotIn("?", row)
                    self.assertIn(row[1:-2], known)
                    self.assertTrue(0 <= u < data.SIZE[p][0] and 0 <= v < data.SIZE[p][1])
                chosen = list(suggest.recommend(data, data.READINGS, values, pool, 3))
                self.assertEqual(len({row[:-2] for row, _ in chosen}), 3)
                self.assertTrue(all(gain > 0 for _, gain in chosen))
                self.assertLessEqual(sum(gain for _, gain in chosen), 1)

    def test_budgets(self):
        """Each method must keep its earlier pixels when the budget grows."""
        data = views.load(Path(__file__).with_name("flight2018_readings.py"))
        with patch.object(evaluation, "fitted", wraps=evaluation.fitted) as fit:
            results = list(evaluation.evaluate(data, 0, 64, [5, 1, 5]))
        self.assertEqual([r["added"] for r in results], [1, 5])
        calls = [{tuple(r[:-2]) for r in call.args[1]} for call in fit.call_args_list]
        self.assertEqual(len(calls), 7)
        for first, later in zip(calls[1:4], calls[4:]):
            self.assertTrue(calls[0] < first < later)
            self.assertEqual(len(first - calls[0]), 1)
            self.assertEqual(len(later - calls[0]), 5)

    def test_hidden_and_obscured(self):
        data = views.load(Path(__file__).with_name("flight2018_readings.py"))
        readings, hidden = evaluation.split(data, random.Random(0), 64)
        self.assertEqual(len(hidden), 64)
        self.assertTrue(hidden.isdisjoint(tuple(r[:-2]) for r in readings))
        for key in hidden:
            places = {tuple(data.CAMERAS[r[0]][:3]) for r in readings if tuple(r[1:-2]) == key[1:]}
            self.assertGreaterEqual(len(places), 2)
        values = evaluation.fitted(data, readings)
        pool = suggest.candidates(data, readings, values)
        row, _ = next(suggest.recommend(data, readings, values, pool, 1))
        frame, u, v = row[0], row[-2], row[-1]
        masked = suggest.candidates(data, readings, values, [(frame, u - 1, v - 1, u + 1, v + 1)])
        self.assertNotIn(row, masked)
        self.assertTrue(any(r[0] == frame for r in masked))
        with self.assertRaises(ValueError):
            suggest.candidates(data, readings + data.CHECKS[:1], values)


if __name__ == "__main__":
    unittest.main()
