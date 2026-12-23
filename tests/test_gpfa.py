import numpy as np
import pytest

from gpfa import TwoRegionGPFA, rbf_kernel


def simulate(n_trials=200, n_bins=20, timescales=(2.0, 6.0), noise=1.0, seed=0):
    """Two 10-neuron regions with smooth shared latents and one private latent each."""
    rng = np.random.default_rng(seed)

    def latent(tau):
        return rng.multivariate_normal(np.zeros(n_bins), rbf_kernel(n_bins, tau), n_trials)

    shared = np.stack([latent(tau) for tau in timescales], axis=1)
    X = []
    for offset in (3, -1):
        C = rng.standard_normal((10, len(timescales)))
        P = rng.standard_normal((10, 1))
        X.append(np.einsum("ik,nkt->nit", C, shared) + np.einsum("ik,nkt->nit", P, latent(3.0)[:, None])
                 + rng.normal(0, noise, (n_trials, 10, n_bins)) + offset)
    return X, shared


def variance_explained(model, X1, X2, n_train):
    prediction = model.fit(X1[:n_train], X2[:n_train]).predict_second(X1[n_train:])
    baseline = X2[:n_train].mean(axis=0)
    return 1 - np.mean((X2[n_train:] - prediction) ** 2) / np.mean((X2[n_train:] - baseline) ** 2)


@pytest.mark.parametrize("smooth", [True, False])
def test_likelihood_never_decreases(smooth):
    (X1, X2), _ = simulate()
    model = TwoRegionGPFA(2, 1, smooth=smooth, n_iters=40).fit(X1, X2)
    assert np.all(np.diff(model.log_likelihoods) > -1e-6)


def test_likelihood_matches_direct_gaussian():
    (X1, X2), _ = simulate(n_trials=30, n_bins=6)
    model = TwoRegionGPFA(2, 1, n_iters=5).fit(X1, X2)
    X = np.concatenate([X1, X2], axis=1) - model.mean
    _, _, value = model._e_step(X, np.einsum("nit,nit->i", X, X))
    cov = np.kron(np.diag(model.R), np.eye(6))
    for c, tau in zip(model.C.T, model.timescales):
        cov += np.kron(np.outer(c, c), rbf_kernel(6, tau))
    flat = X.reshape(30, -1)
    direct = -0.5 * (cov.shape[0] * np.log(2 * np.pi) + np.linalg.slogdet(cov)[1]
                     + np.mean(np.sum(flat * np.linalg.solve(cov, flat.T).T, axis=1)))
    assert value == pytest.approx(direct)


def test_recovers_timescales():
    (X1, X2), _ = simulate(n_trials=400, noise=0.5)
    model = TwoRegionGPFA(2, 1, n_iters=150).fit(X1, X2)
    np.testing.assert_allclose(np.sort(model.timescales[:2]), [2.0, 6.0], rtol=0.25)


def test_private_loadings_stay_out_of_the_other_region():
    (X1, X2), _ = simulate()
    model = TwoRegionGPFA(2, 1, n_iters=5).fit(X1, X2)
    assert np.all(model.C[10:, 2] == 0) and np.all(model.C[:10, 3] == 0)
    assert np.any(model.C[:10, 2] != 0) and np.any(model.C[10:, 3] != 0)


def test_smoothness_helps_when_the_data_are_smooth_and_noisy():
    (X1, X2), _ = simulate(noise=3.0)
    smooth = variance_explained(TwoRegionGPFA(2, 1), X1, X2, 150)
    unsmoothed = variance_explained(TwoRegionGPFA(2, 1, smooth=False), X1, X2, 150)
    assert smooth > unsmoothed + 0.02


def test_finds_nothing_when_regions_are_unrelated():
    (X1, X2), _ = simulate()
    unrelated = np.random.default_rng(1).permutation(X2)
    assert variance_explained(TwoRegionGPFA(2, 1), X1, unrelated, 150) < 0.02


def test_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        TwoRegionGPFA(1).fit(np.zeros((5, 2, 4)), np.zeros((4, 2, 4)))
