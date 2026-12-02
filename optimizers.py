"""Long-only, fully invested portfolio targets from past daily returns."""
import cvxpy as cp
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf


def solve(objective, x, constraints=()):
    problem = cp.Problem(cp.Minimize(objective), constraints)
    problem.solve(solver="CLARABEL")
    if problem.status != cp.OPTIMAL or not np.isfinite(x.value).all() or x.value.min() < -1e-7:
        raise RuntimeError(f"Invalid portfolio solution ({problem.status})")
    values = x.value.clip(min=0)
    return values / values.sum()


def mean_variance(mu, cov, aversion):
    x = cp.Variable(len(mu))
    return solve(aversion / 2 * cp.quad_form(x, cov) - mu @ x, x, [x >= 0, cp.sum(x) == 1])


def posterior(cov, assets, views, aversion):
    prior = aversion * cov @ (np.ones(len(assets)) / len(assets))
    rows, forecasts, confidences = [], [], []
    for view in views:
        exposure = view["exposure"]
        p = np.array([exposure.get(asset, 0) for asset in assets], dtype=float)
        q, c = view["annual_excess_return"], view["confidence"]
        if (set(exposure) - set(assets) or not p.any() or not np.isfinite(p).all()
                or not np.isfinite(q) or not 0 <= c <= 1):
            raise ValueError(f"Invalid Black-Litterman view: {view}")
        if c > 0:
            rows.append(p)
            forecasts.append(q)
            confidences.append(c)
    if not rows:
        return prior
    p, c = np.array(rows), np.array(confidences)
    # A common tau cancels because view uncertainty scales with prior uncertainty.
    projected = p @ cov @ p.T
    omega = np.diag(projected.diagonal() * (1 - c) / c)
    system = projected + omega
    delta = forecasts - p @ prior
    update = np.linalg.lstsq(system, delta, rcond=None)[0]
    if not np.allclose(system @ update, delta):
        raise ValueError("Inconsistent fully confident views")
    return prior + cov @ p.T @ update


def hrp(cov):
    vol = np.sqrt(cov.diagonal())
    corr = (cov / np.outer(vol, vol)).clip(-1, 1)
    distance = np.sqrt((1 - corr) / 2)
    order = leaves_list(linkage(squareform(distance, checks=False), method="single"))
    weights = np.ones(len(vol))

    def variance(group):
        block = cov[np.ix_(group, group)]
        inv = 1 / block.diagonal()
        w = inv / inv.sum()
        return w @ block @ w

    def bisect(group):
        if len(group) > 1:
            left, right = np.split(group, [len(group) // 2])
            a, b = variance(left), variance(right)
            weights[left] *= b / (a + b)
            weights[right] *= a / (a + b)
            bisect(left)
            bisect(right)

    bisect(order)
    return weights


def targets(history, views):
    cov = LedoitWolf().fit(history).covariance_ * 252
    aversion = 3
    x = cp.Variable(len(cov), pos=True)
    return {
        "Markowitz": mean_variance(history.mean().to_numpy() * 252, cov, aversion),
        "Black-Litterman": mean_variance(posterior(cov, history.columns, views, aversion), cov, aversion),
        "HRP": hrp(cov),
        "ERC": solve(cp.quad_form(x, cov) / 2 - cp.sum(cp.log(x)) / len(cov), x),
    }
