"""python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import local
from common import KINDS, accuracy, group, margin, one_kind_each, test_filings as filings, train_titles
from net import Net
from test2_remember import prompts, sales
from test4_worth import caught_up, draw


def test_backpropagation_matches_measured_slopes():
    r = np.random.default_rng(1)
    X, y, net = r.random((7, 5)), r.integers(0, 3, 7), Net(5, 4, 3, seed=2)
    net.p = {k: v.astype(np.float64) for k, v in net.p.items()}
    slopes = net.slopes(X, y)
    for name, weights in net.p.items():
        for at in np.ndindex(weights.shape):
            was = weights[at]
            weights[at] = was + 1e-6; up = net.loss(X, y)
            weights[at] = was - 1e-6; down = net.loss(X, y)
            weights[at] = was
            assert slopes[name][at] == pytest.approx((up - down) / 2e-6, abs=1e-6)


def test_the_net_learns_something_a_straight_line_cannot():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 50, dtype=np.float32)
    y = np.array([0, 1, 1, 0] * 50)
    assert (Net(2, 16, 2, seed=1).fit(X, y, rounds=60, batch=20, rate=0.01).predict(X) == y).all()


def test_occupation_codes():
    assert [group(c) for c in ("15-1252.00", "15-2051.01", "15-2051.00", "13-1081.02", "29-1141.00", "15-1299.09", "15-1299.08")] == \
        ["Software", "BI analyst", "Data scientist", "Logistics", "Other", "Project management", "Other"]


def test_files_hold_what_the_readme_says():
    assert sum(n for *_, n in train_titles()) == 226_600
    test, known = filings(), set(one_kind_each())
    assert len(test) == 4000 and all((t in known) == seen for t, _, seen in test)
    assert {k for _, k, _ in test} == set(KINDS)


def test_a_sample_has_the_size_asked_for_and_repeats():
    pairs = train_titles()
    a, b = draw(pairs, 1000, 3), draw(pairs, 1000, 3)
    assert sum(a.values()) == 1000 and a == b and a != draw(pairs, 1000, 4)
    assert all(n <= dict(((t, k), m) for t, k, m in pairs)[key] for key, n in a.items())


def test_worth_is_read_off_the_curve():
    curve = [(100, [0.5]), (1000, [0.7]), (10_000, [0.8])]
    assert caught_up(curve, 0.6) == round(10 ** 2.5) and caught_up(curve, 0.9) is None and caught_up(curve, 0.4) == 100


def test_the_disguise_only_changes_the_scale():
    asks, truth = prompts(sales())
    assert len(asks["named"]) == len(asks["hidden"]) == len(asks["blank"]) == len(truth) > 170
    for key in ("2012-01", "2020-04", "2026-11"):
        numbers = lambda way: np.array([float(line.rsplit(": ", 1)[1]) for line in asks[way][key].split("\n\n")[0].splitlines()[1:]])
        ratio = numbers("hidden") / numbers("named")
        assert len(ratio) == 36 and ratio.std() / ratio.mean() < 0.002
        assert ratio.mean() == pytest.approx(truth[key]["hidden"] / truth[key]["named"], rel=0.001)
        assert key[:4] not in asks["hidden"][key] and "U.S." not in asks["hidden"][key]
        assert key[:4] in asks["named"][key].splitlines()[-1]


def test_accuracy_and_its_margin():
    assert accuracy("aab", "abb") == pytest.approx(2 / 3)
    assert margin(0.5, 10_000) == pytest.approx(0.0098)


def test_stands_aside_for_someone_else_and_then_goes_on(monkeypatch):
    now = {"mine:8b": "1", "someone else:7b": "1"}
    monkeypatch.setattr(local, "loaded", lambda: now)
    monkeypatch.setattr(local.time, "sleep", lambda s: None)
    local.IDLE.clear()
    assert local.busy("mine:8b")
    local.stand_aside("mine:8b", quiet=0.01)
    assert not local.busy("mine:8b")                 # still on the card, but idle
    now["someone else:7b"] = "2"
    assert local.busy("mine:8b")                     # it answered something again
