import numpy as np
import pytest

from PCCA import PCCA


def two_views(n=2000, shared=2, seed=0):
    """Two 6-feature views driven by the same latents, plus independent noise."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, shared))
    W1, W2 = rng.standard_normal((2, 6, shared)) * 2
    X1 = Z @ W1.T + rng.normal(0, 0.5, (n, 6)) + 3
    X2 = Z @ W2.T + rng.normal(0, 0.5, (n, 6)) - 1
    return X1, X2, W1, W2


def test_likelihood_never_decreases():
    X1, X2, _, _ = two_views()
    model = PCCA(2, 60, regularization=0).fit(X1, X2)
    assert np.all(np.diff(model.log_likelihoods) > -1e-8)


def test_recovers_cross_covariance():
    X1, X2, W1, W2 = two_views(n=20000)
    W = PCCA(2, 300, regularization=0).fit(X1, X2).W
    # W is only identified up to rotation, so compare W1 W2', which is not affected.
    np.testing.assert_allclose(W[:6] @ W[6:].T, W1 @ W2.T, atol=0.3)


def test_model_covariance_matches_data():
    X1, X2, _, _ = two_views(n=20000)
    model = PCCA(2, 300, regularization=0).fit(X1, X2)
    fitted = model.W @ model.W.T + model.Psi
    np.testing.assert_allclose(fitted, np.cov(np.hstack([X1, X2]).T), atol=0.3)
    assert np.all(model.Psi[:6, 6:] == 0)


def test_predicts_other_view_only_when_structure_is_shared():
    X1, X2, _, _ = two_views()
    unrelated = np.random.default_rng(1).permutation(X2)

    def relative_error(target):
        prediction = PCCA(2, 100).fit(X1[:1500], target[:1500]).predict_second(X1[1500:])
        baseline = np.mean((target[1500:] - target[:1500].mean(axis=0)) ** 2)
        return np.mean((target[1500:] - prediction) ** 2) / baseline

    assert relative_error(X2) < 0.2
    assert relative_error(unrelated) > 0.95


def test_sample_has_requested_size():
    X1, X2, _, _ = two_views(n=300)
    S1, S2 = PCCA(2, 10).fit(X1, X2).sample(7)
    assert S1.shape == S2.shape == (7, 6)


def test_rejects_mismatched_trials():
    with pytest.raises(ValueError):
        PCCA(1).fit(np.zeros((5, 2)), np.zeros((4, 2)))
