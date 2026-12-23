"""Two-region Gaussian process factor analysis, fitted with EM.

GPFA (Yu et al., 2009) describes the activity of many neurons with a few hidden
signals that change smoothly over time. This version models two regions at once,
with some hidden signals shared by both regions and some private to each:

    x1(t) = C1 shared(t) + P1 private1(t) + mean1(t) + noise
    x2(t) = C2 shared(t) + P2 private2(t) + mean2(t) + noise

Each hidden signal has a Gaussian process prior over time with its own
timescale. The private signals matter: without them, activity that lives in only
one region would be pushed into the shared signals (Gokcen et al., 2022).

Set `smooth=False` to replace every Gaussian process with independent time bins.
That is ordinary factor analysis with the same shared/private layout, so the
difference between the two measures what temporal smoothness adds.

References:
    Yu et al. (2009), Gaussian-Process Factor Analysis for Low-Dimensional
        Single-Trial Analysis of Neural Population Activity.
    Gokcen et al. (2022), Disentangling the Flow of Signals Between Populations
        of Neurons.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

GP_NOISE = 1e-3  # small independent part of each latent, as in Yu et al.


def rbf_kernel(n_bins, timescale):
    """Squared-exponential covariance between time bins. `timescale` is in bins."""
    lag = np.subtract.outer(np.arange(n_bins), np.arange(n_bins))
    return (1 - GP_NOISE) * np.exp(-lag ** 2 / (2 * timescale ** 2)) + GP_NOISE * np.eye(n_bins)


class TwoRegionGPFA:
    """Data have shape (trials, neurons, bins), with matching trials and bins."""

    def __init__(self, n_shared, n_private=0, smooth=True, n_iters=100,
                 init_timescale=3.0, min_noise=0.01):
        self.n_shared = n_shared
        self.n_private = n_private
        self.smooth = smooth
        self.n_iters = n_iters
        self.init_timescale = init_timescale
        self.min_noise = min_noise  # floor, as a share of each neuron's variance

    # ----------------------------------------------------------------- fitting

    def fit(self, X1, X2):
        if X1.shape[0] != X2.shape[0] or X1.shape[2] != X2.shape[2]:
            raise ValueError("X1 and X2 need the same trials and time bins.")
        self.p1, self.p2, self.n_bins = X1.shape[1], X2.shape[1], X1.shape[2]
        self.k = self.n_shared + 2 * self.n_private
        X = np.concatenate([X1, X2], axis=1).astype(float)
        self.mean = X.mean(axis=0)
        X = X - self.mean

        # Which latents each region is allowed to use.
        shared = np.arange(self.n_shared)
        private1 = self.n_shared + np.arange(self.n_private)
        private2 = private1 + self.n_private
        self.rows = (slice(0, self.p1), slice(self.p1, None))
        self.latents = (np.r_[shared, private1], np.r_[shared, private2])

        self._initialize(X)
        power = np.einsum("nit,nit->i", X, X)
        self.log_likelihoods = []
        for _ in range(self.n_iters):
            Z, cov, log_likelihood = self._e_step(X, power)
            self.log_likelihoods.append(log_likelihood)
            self._m_step(X, power, Z, cov)
        return self

    def _initialize(self, X):
        """Shared loadings from the cross-region covariance, private from what is left."""
        n = X.shape[0] * X.shape[2]
        S = np.einsum("nit,njt->ij", X, X, optimize=True) / n
        r1, r2 = self.rows
        U, s, Vt = np.linalg.svd(S[r1, r2], full_matrices=False)
        self.C = np.zeros((self.p1 + self.p2, self.k))
        self.C[r1, :self.n_shared] = U[:, :self.n_shared] * np.sqrt(s[:self.n_shared])
        self.C[r2, :self.n_shared] = Vt[:self.n_shared].T * np.sqrt(s[:self.n_shared])
        for r, used in zip(self.rows, self.latents):
            private = used[self.n_shared:]
            if len(private):
                left = S[r, r] - self.C[r] @ self.C[r].T
                values, vectors = np.linalg.eigh(left)
                top = np.argsort(values)[::-1][:len(private)]
                scale = np.sqrt(np.maximum(values[top], 1e-6) / 2)
                self.C[r, private] = vectors[:, top] * scale
        self.noise_floor = np.maximum(self.min_noise * np.diag(S), 1e-6)
        self.R = np.maximum(np.diag(S) / 2, self.noise_floor)

        # Timescales to choose from: 0.3 bins to 3 windows, in steps of about 0.5%.
        self.grid = np.geomspace(0.3, 3 * self.n_bins, 1 + int(200 * np.log(10 * self.n_bins)))
        kernels = [rbf_kernel(self.n_bins, tau) for tau in self.grid]
        self.grid_inverses = np.stack([np.linalg.inv(K) for K in kernels])
        self.grid_logdets = np.array([np.linalg.slogdet(K)[1] for K in kernels])
        nearest = np.argmin(np.abs(self.grid - self.init_timescale))
        self.timescales = np.full(self.k, self.grid[nearest])

    def _posterior_cov(self, C, R):
        """Covariance of the latents given one trial. It is the same for every trial."""
        T = self.n_bins
        information = (C / R[:, None]).T @ C
        if not self.smooth:  # bins are independent, so one small matrix covers them all
            precision = information + np.eye(self.k)
            return (np.kron(np.linalg.inv(precision), np.eye(T)),
                    T * np.linalg.slogdet(precision)[1])
        precision = np.kron(information, np.eye(T))
        logdet_prior = 0.0
        for i, tau in enumerate(self.timescales):
            K = rbf_kernel(T, tau)
            block = slice(i * T, (i + 1) * T)
            precision[block, block] += np.linalg.inv(K)
            logdet_prior += np.linalg.slogdet(K)[1]
        factor = cho_factor(precision, lower=True)
        cov = cho_solve(factor, np.eye(len(precision)))
        logdet_precision = 2 * np.log(np.diag(factor[0])).sum()
        return (cov + cov.T) / 2, logdet_prior + logdet_precision

    def _project(self, X, C, R):
        """C' R^-1 x for every trial, flattened to (trials, latents * bins)."""
        return np.einsum("ik,nit->nkt", C / R[:, None], X, optimize=True).reshape(len(X), -1)

    def _e_step(self, X, power):
        n, p, T = X.shape
        cov, logdet = self._posterior_cov(self.C, self.R)
        b = self._project(X, self.C, self.R)
        Z = b @ cov
        fit_term = (power / self.R).sum() - np.einsum("ij,ij->", b, Z)
        log_likelihood = -0.5 * (n * T * (p * np.log(2 * np.pi) + np.log(self.R).sum())
                                 + n * logdet + fit_term)
        return Z.reshape(n, self.k, T), cov, log_likelihood / n

    def _m_step(self, X, power, Z, cov):
        n, _, T = X.shape
        cov4 = cov.reshape(self.k, T, self.k, T)
        Ezz = (np.einsum("nit,njt->ij", Z, Z, optimize=True)
               + n * np.einsum("itjt->ij", cov4))
        Xz = np.einsum("nit,nkt->ik", X, Z, optimize=True)
        for r, used in zip(self.rows, self.latents):
            loadings = np.linalg.solve(Ezz[np.ix_(used, used)], Xz[r][:, used].T).T
            block = np.zeros_like(self.C[r])
            block[:, used] = loadings
            self.C[r] = block
        self.R = np.maximum((power - np.einsum("ik,ik->i", self.C, Xz)) / (n * T),
                            self.noise_floor)
        if self.smooth:
            for i in range(self.k):
                second_moment = Z[:, i].T @ Z[:, i] / n + cov4[i, :, i, :]
                self.timescales[i] = self._best_timescale(second_moment)

    def _best_timescale(self, second_moment):
        """Most likely timescale on a fine grid. The current value is always on it."""
        cost = self.grid_logdets + np.einsum("gij,ij->g", self.grid_inverses, second_moment)
        return self.grid[np.argmin(cost)]

    # ----------------------------------------------------------------- using it

    def transform(self, X1, X2):
        """Posterior mean of the latents, shape (trials, latents, bins), shared first."""
        X = np.concatenate([X1, X2], axis=1) - self.mean
        cov, _ = self._posterior_cov(self.C, self.R)
        return (self._project(X, self.C, self.R) @ cov).reshape(len(X), self.k, self.n_bins)

    def predict_second(self, X1):
        """Predict region 2 on new trials from region 1 alone."""
        r1, r2 = self.rows
        C1, R1 = self.C[r1], self.R[r1]
        cov, _ = self._posterior_cov(C1, R1)
        Z = (self._project(X1 - self.mean[r1], C1, R1) @ cov).reshape(len(X1), self.k, -1)
        return np.einsum("ik,nkt->nit", self.C[r2], Z, optimize=True) + self.mean[r2]
