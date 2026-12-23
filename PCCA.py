"""Probabilistic canonical correlation analysis, fitted with EM.

Adapted from Gregory Gundersen's implementation:
https://github.com/gwgundersen/ml/blob/master/probabilistic_canonical_correlation_analysis.py

References in comments:
    Bach & Jordan (2006), A Probabilistic Interpretation of Canonical Correlation Analysis.
    Ghahramani & Hinton (1996), The EM Algorithm for Mixtures of Factor Analyzers.
"""

import numpy as np


class PCCA:
    """Two views that share latent factors: x_i = W_i z + mean_i + noise_i.

    The noise covariance is block diagonal, so anything correlated across the
    two views has to go through the shared latent variable z.
    """

    def __init__(self, n_components, n_iters=100, regularization=1e-3, seed=0):
        self.k = n_components
        self.n_iters = n_iters
        self.reg = regularization
        self.seed = seed

    def fit(self, X1, X2):
        """Fit by EM. X1 and X2 have shape (samples, features) with matching rows."""
        if len(X1) != len(X2):
            raise ValueError("X1 and X2 need the same number of samples.")
        self.p1, self.p2 = X1.shape[1], X2.shape[1]
        X = np.hstack([X1, X2])
        self.mean = X.mean(axis=0)
        X = X - self.mean
        self.S = X.T @ X / len(X)

        rng = np.random.default_rng(self.seed)
        scale = np.sqrt(np.diag(self.S).mean() / self.k)
        self.W = scale * rng.standard_normal((self.p1 + self.p2, self.k))
        self.Psi = self._block_diagonal(self.S)

        self.log_likelihoods = [self._log_likelihood()]
        for _ in range(self.n_iters):
            self._em_step()
            self.log_likelihoods.append(self._log_likelihood())
        return self

    def transform(self, X1, X2):
        """Posterior mean of the shared latents, shape (samples, components)."""
        return (np.hstack([X1, X2]) - self.mean) @ self._posterior(self.W, self.Psi)[0].T

    def fit_transform(self, X1, X2):
        return self.fit(X1, X2).transform(X1, X2)

    def reconstruct(self, X1, X2):
        """Expected value of both views given the shared latents."""
        X = self.transform(X1, X2) @ self.W.T + self.mean
        return X[:, :self.p1], X[:, self.p1:]

    def predict_second(self, X1):
        """Predict view 2 from view 1 alone, through the shared latents."""
        beta, _ = self._posterior(self.W[:self.p1], self.Psi[:self.p1, :self.p1])
        Z = (X1 - self.mean[:self.p1]) @ beta.T
        return Z @ self.W[self.p1:].T + self.mean[self.p1:]

    def sample(self, n_samples, rng=None):
        """Draw new data from the fitted model."""
        rng = np.random.default_rng() if rng is None else rng
        Z = rng.standard_normal((n_samples, self.k))
        noise = rng.multivariate_normal(np.zeros(len(self.Psi)), self.Psi, size=n_samples)
        X = Z @ self.W.T + self.mean + noise
        return X[:, :self.p1], X[:, self.p1:]

    # ----------------------------------------------------------------- internals

    @staticmethod
    def _posterior(W, Psi):
        """Projection beta and covariance M of p(z | x) (Ghahramani & Hinton, eq. 2)."""
        Psi_inv_W = np.linalg.solve(Psi, W)
        M = np.linalg.inv(np.eye(W.shape[1]) + W.T @ Psi_inv_W)
        return M @ Psi_inv_W.T, M

    def _em_step(self):
        beta, M = self._posterior(self.W, self.Psi)
        S_beta = self.S @ beta.T
        Ezz = M + beta @ S_beta
        self.W = np.linalg.solve(Ezz, S_beta.T).T
        # Uses E[zz'], not just E[z]E[z]', so latent uncertainty stays in the noise term.
        self.Psi = self._block_diagonal(self.S - self.W @ S_beta.T)

    def _block_diagonal(self, A):
        out = np.zeros_like(A)
        p1 = self.p1
        out[:p1, :p1] = A[:p1, :p1]
        out[p1:, p1:] = A[p1:, p1:]
        return (out + out.T) / 2 + self.reg * np.eye(len(A))

    def _log_likelihood(self):
        """Average log-likelihood per sample."""
        C = self.W @ self.W.T + self.Psi
        _, logdet = np.linalg.slogdet(C)
        return -0.5 * (len(C) * np.log(2 * np.pi) + logdet
                       + np.trace(np.linalg.solve(C, self.S)))
