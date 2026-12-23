import numpy as np
import pandas as pd

import compare_models


def score(monkeypatch, A, B):
    trials = pd.DataFrame({"unused": np.zeros(len(A))})
    monkeypatch.setattr(compare_models, "load_counts", lambda *args, **kwargs: ((A, B), trials))
    rows = compare_models.score_recording(({"name": "r", "mouse": "m"}, None,
                                           {"models": ["Ridge"], "quick": True}))
    return {row["condition"]: row["variance_explained"] for row in rows}


def regions(signal, rng):
    """Two 12-neuron regions that follow the same per-trial signal."""
    return [2 + signal[:, None, None] * rng.uniform(0.5, 1, (1, 12, 1))
            + rng.normal(0, 0.3, (len(signal), 12, 6)) for _ in range(2)]


def test_control_catches_slow_drift(monkeypatch):
    rng = np.random.default_rng(0)
    drift = np.sin(np.arange(400) * 2 * np.pi / 200)
    scores = score(monkeypatch, *regions(drift, rng))
    assert scores["aligned"] > 0.5 and scores["shifted"] > 0.5


def test_control_is_near_zero_for_trial_specific_signals(monkeypatch):
    rng = np.random.default_rng(0)
    scores = score(monkeypatch, *regions(rng.normal(size=400), rng))
    assert scores["aligned"] > 0.5 and scores["shifted"] < 0.05


def test_neuron_that_wakes_up_in_the_test_block_is_harmless(monkeypatch):
    rng = np.random.default_rng(0)
    A, B = regions(rng.normal(size=400), rng)
    A[:300, 0] = 0
    A[300:, 0] = 3
    assert score(monkeypatch, A, B)["aligned"] > 0.5
