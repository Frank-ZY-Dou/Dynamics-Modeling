import numpy as np
import pytest
from probe import (
    FAULT,
    LOAD,
    PUSH,
    Affine,
    Lookup,
    Signals,
    choose_terms,
    design,
    filtered,
    grams,
    hysteresis,
)


def test_search_matches_exact_ridge():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(100, 32))
    y = rng.normal(size=(100, 3))
    terms = choose_terms(x, y)
    z = (x - x.mean(0)) / x.std(0)
    for i, t in enumerate(terms):
        errors = []
        for j in range(x.shape[1]):
            if j in terms[:i]:
                errors.append(np.inf)
                continue
            part = z[:, terms[:i] + [j]]
            model = Affine.fit(part, y)
            errors.append(np.square(y - model(part)).sum() / len(y) + 0.001 * np.square(model.coeff).sum())
        assert t == np.argmin(errors)


@pytest.mark.parametrize("suite", [LOAD, PUSH, FAULT])
def test_no_future(suite):
    rng = np.random.default_rng(15)
    a = Signals(rng.normal(size=(400, 5)), rng.normal(size=(400, 5)) * 400)
    b = Signals(a.command[:195].copy(), a.current[:195].copy())
    for extended, short in zip(design(a, suite), design(b, suite), strict=True):
        np.testing.assert_allclose(extended[:195], short, atol=1e-10)
    y = rng.normal(size=(400, 3 if suite == PUSH else 1))
    np.testing.assert_array_equal(filtered(y, a, suite, "dense")[:195], filtered(y[:195], b, suite, "dense"))
    c = Signals(a.command, a.current * 17.0)
    np.testing.assert_array_equal(design(a, suite)[1][:, :10], design(c, suite)[1][:, :10])


def test_hysteresis():
    assert hysteresis(np.array([0.4, 0.9, 0.3, 0.05, 0.34, 0.82]), 0.2, 0.8).tolist() == [0, 1, 1, 0, 0, 1]
    assert grams("pick_place_500g") == 500 and grams("go_up_and_stay_still_with_object_400g") == 400
    assert grams("pick_place_no_force") == 0


def test_memory():
    x = np.repeat(np.arange(30.0)[:, None], 2, axis=0)
    y = np.arange(len(x))[:, None]
    m = Lookup.fit(x, y)
    np.testing.assert_allclose(m(x[:1]), [[20.5]])
    np.testing.assert_allclose(m(x[-1:]), [[38.5]])


def test_commands_exclude_grasp_current() -> None:
    from probe import fit_readouts

    rng = np.random.default_rng(101)
    n = 301
    rec = {
        "goal_positions": rng.normal(size=(n, 5)),
        "goal_aperture": rng.normal(size=n),
        "currents": rng.normal(size=(n, 5)),
        "forces": np.full((n, 3), -1.0),
    }
    predict, _ = fit_readouts([("go_up_stay_200g", rec)], LOAD)
    u = Signals.from_record(rec).command
    open_hand = Signals(u, np.zeros_like(u))
    closed_hand = Signals(u, np.full_like(u, -300))
    for s in (open_hand, closed_hand):
        y = predict(s)["commands"]
        np.testing.assert_allclose(filtered(y, s, LOAD, "commands"), -1)
    assert not np.any(filtered(y, open_hand, LOAD, "memory"))
    np.testing.assert_allclose(filtered(y, closed_hand, LOAD, "memory"), -1)


def test_choices_exclude_reference_and_commands() -> None:
    import pandas as pd
    from probe import METHODS
    from sensing import select

    v = pd.DataFrame(
        {
            "push_replay_N": [0, 5, 1, 2, 3, 4, 0],
            "loaded_N": [0, 5, 3, 4, 2, 1, 0],
            "f1": [1, 0.7, 0.1, 0.2, 0.8, 0.6, 1],
        },
        index=METHODS,
    )
    assert select(v) == {PUSH: "dense", LOAD: "memory", FAULT: "phases"}
    v.loc["sparse", "f1"] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        select(v)


def test_transfer_sources() -> None:
    from transfer import training_paths

    paths = training_paths()
    assert len(paths) == 80 and all(path.is_file() for path in paths)
    assert all(path.parent.name == "train" and path.parents[2].name == "force_unlabeled" for path in paths)


def test_removed_mass_covers_both_actions() -> None:
    from pathlib import Path

    from protocol import ROOT, configuration, task_paths

    config = configuration(LOAD)
    for mass in (200, 300, 400, 500):
        queries = {q for q in task_paths(config, "test") if grams(q) == mass}
        excluded = [p for p in config["datasets"] if grams(Path(p).parents[1].name) == mass]
        assert len(queries) == (1 if mass == 500 else 2)
        assert {ROOT / Path(p).parents[1] for p in excluded} == {
            task_paths(config, "test")[q].parents[1] for q in queries
        }
        assert len(excluded) == 8 * len(queries)
