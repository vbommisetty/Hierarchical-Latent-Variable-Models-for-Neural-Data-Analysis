import numpy as np
import pandas as pd
import pytest

from preprocessing import (find_shared_probe, permutation_test, region_cluster_ids,
                           sort_trials_condition)


def test_region_filter_keeps_only_that_region():
    clusters = {"cluster_id": np.array([4, 7, 9]), "acronym": np.array(["SCdg", "SCiw", "SCdg"])}
    assert region_cluster_ids(clusters, "SCdg").tolist() == [4, 9]


def test_shared_probe_covers_both_regions():
    class FakeONE:
        probes = {"SCdg": ["a", "b"], "SCiw": ["b", "c"], "VPM": ["z"]}

        def search_insertions(self, atlas_acronym, query_type):
            return self.probes[atlas_acronym]

    assert find_shared_probe(FakeONE(), ["SCdg", "SCiw"]) == "b"
    with pytest.raises(ValueError):
        find_shared_probe(FakeONE(), ["SCdg", "VPM"])


def test_null_has_the_right_spread():
    rng = np.random.default_rng(0)
    rates = rng.normal(0, 1, (400, 5))
    is_right = np.arange(400) < 200
    _, null, _ = permutation_test(rates, is_right, n_shuffles=4000, rng=rng)
    expected = np.sqrt(1 / 200 + 1 / 200)  # standard error of a difference in means
    np.testing.assert_allclose(null.std(axis=0), expected, rtol=0.1)


def test_finds_a_real_difference_and_only_there():
    rng = np.random.default_rng(0)
    rates = rng.normal(5, 1, (300, 10))
    is_right = rng.permutation(np.arange(300) < 150)
    rates[is_right, 6:] += 2
    observed, _, reject = permutation_test(rates, is_right, n_shuffles=2000, rng=rng)
    assert reject.tolist() == [False] * 6 + [True] * 4
    assert np.all(observed[6:] > 1)


def test_left_right_blocks_follow_the_stimulus_side():
    nan = np.nan
    trials = pd.DataFrame({"contrastLeft": [1.0, nan, 0.0, nan], "contrastRight": [nan, 0.5, nan, 0.0]})
    order, dividers, _, labels = sort_trials_condition(trials, "left-right")
    assert order.tolist() == [0, 2, 1, 3] and dividers == [2]
    assert labels == ["Left stimulus", "Right stimulus"]
