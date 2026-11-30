"""A small, dependency-free Bayesian optimizer (Gaussian process + expected
improvement) for low-dimensional, expensive objective functions.

The search runs on the unit cube [0, 1]^d; `pfmphase.fit` maps the model
parameters onto it. Only numpy and scipy are needed.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import erf
from scipy.stats import qmc


def _matern52(X1, X2, ls):
    d = np.sqrt((((X1[:, None, :] - X2[None, :, :]) / ls) ** 2).sum(-1))
    s = np.sqrt(5.0) * d
    return (1.0 + s + s * s / 3.0) * np.exp(-s)


class GaussianProcess:
    """GP regression with a Matern-5/2 kernel and one length scale per
    dimension. Hyper-parameters are set by maximizing the marginal likelihood."""

    def __init__(self, noise_bounds=(1e-6, 1e-1)):
        self.noise_bounds = noise_bounds

    def _nll(self, theta, X, y):
        d = X.shape[1]
        ls, sf2, sn2 = np.exp(theta[:d]), np.exp(theta[d]), np.exp(theta[d + 1])
        K = sf2 * _matern52(X, X, ls) + (sn2 + 1e-10) * np.eye(len(X))
        try:
            c = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e10
        alpha = cho_solve(c, y)
        return 0.5 * y @ alpha + np.log(np.diag(c[0])).sum() + 0.5 * len(y) * np.log(2 * np.pi)

    def fit(self, X, y, n_restarts=4, seed=0):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.X = X
        self.mu, self.sd = y.mean(), max(y.std(), 1e-12)
        ys = (y - self.mu) / self.sd
        d = X.shape[1]
        bounds = [(np.log(0.03), np.log(10.0))] * d + [(np.log(0.05), np.log(20.0))] + \
                 [tuple(np.log(self.noise_bounds))]
        rng = np.random.default_rng(seed)
        starts = [np.r_[np.log(0.5) * np.ones(d), 0.0, np.log(1e-3)]]
        starts += [np.array([rng.uniform(lo, hi) for lo, hi in bounds]) for _ in range(n_restarts)]
        best = None
        for t0 in starts:
            r = minimize(self._nll, t0, args=(X, ys), method="L-BFGS-B", bounds=bounds)
            if best is None or r.fun < best.fun:
                best = r
        th = best.x
        self.ls, self.sf2, self.sn2 = np.exp(th[:d]), np.exp(th[d]), np.exp(th[d + 1])
        K = self.sf2 * _matern52(X, X, self.ls) + (self.sn2 + 1e-10) * np.eye(len(X))
        self._c = cho_factor(K, lower=True)
        self._alpha = cho_solve(self._c, ys)
        return self

    def predict(self, Xs):
        Xs = np.atleast_2d(np.asarray(Xs, float))
        Ks = self.sf2 * _matern52(Xs, self.X, self.ls)
        mu = Ks @ self._alpha
        v = cho_solve(self._c, Ks.T)
        var = np.maximum(self.sf2 - (Ks * v.T).sum(1), 1e-12)
        return self.mu + self.sd * mu, self.sd * np.sqrt(var)


def expected_improvement(mu, sd, best, xi=0.0):
    """Expected improvement for minimization."""
    z = (best - mu - xi) / sd
    cdf = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
    pdf = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    return (best - mu - xi) * cdf + sd * pdf


def propose(X, y, rng, n_candidates=4096):
    """Next point to evaluate, by maximizing expected improvement."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    d = X.shape[1]
    gp = GaussianProcess().fit(X, y, seed=int(rng.integers(1 << 30)))
    cand = [rng.random((n_candidates, d))]
    for i in np.argsort(y)[:3]:              # local refinement around the best points
        for s in (0.02, 0.08):
            cand.append(np.clip(X[i] + s * rng.standard_normal((n_candidates // 8, d)), 0, 1))
    cand = np.vstack(cand)
    mu, sd = gp.predict(cand)
    ei = expected_improvement(mu, sd, y.min())
    for j in np.argsort(-ei):
        if np.min(np.abs(X - cand[j]).max(axis=1)) > 1e-4:     # not a repeat
            return cand[j]
    return rng.random(d)


def minimize_bo(func, dim, n_init=10, n_iter=30, seed=0, X0=None, y0=None, callback=None):
    """Minimize func(x), x in [0, 1]^dim.

    n_init : points of the initial space-filling (Latin hypercube) design.
    n_iter : Bayesian-optimization iterations after the initial design.
    X0, y0 : earlier evaluations to continue from (they count towards n_init
             and n_iter).
    callback(i, x, y) is called after each new evaluation.
    Returns (X, y) with every evaluation, in order.
    """
    rng = np.random.default_rng(seed)
    X = [] if X0 is None else [np.asarray(x, float) for x in X0]
    y = [] if y0 is None else [float(v) for v in y0]
    if len(X) < n_init:
        design = qmc.LatinHypercube(d=dim, seed=seed).random(n_init)
    total = n_init + n_iter
    while len(X) < total:
        i = len(X)
        x = design[i] if i < n_init else propose(np.array(X), np.array(y), rng)
        val = float(func(x))
        X.append(np.asarray(x, float))
        y.append(val)
        if callback:
            callback(i, x, val)
    return np.array(X), np.array(y)
