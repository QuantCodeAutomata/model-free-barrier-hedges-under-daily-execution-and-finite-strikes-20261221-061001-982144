"""Tail statistics and calendar-expiry cluster bootstrap inference (paper Sec. 4 'Inference', Sec. 5)."""

from typing import Callable

import numpy as np
from scipy import stats as sst

from src import config


def es(x: np.ndarray, level: float = config.ES_LEVEL) -> float:
    """Expected shortfall of the worst ``level`` fraction of x: mean of the worst tenth (Acerbi-Tasche).

    For a fractional count the boundary observation enters with the remaining weight, so that the estimator is
    the exact Acerbi-Tasche ES of the empirical distribution.
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return float("nan")
    srt = np.sort(x)[::-1]
    m = level * x.size
    k = int(np.floor(m))
    total = srt[:k].sum() + (m - k) * (srt[k] if k < x.size else 0.0)
    return float(total / m)


def quantile_table(x: np.ndarray, probs: tuple[float, ...] = (0.5, 0.75, 0.9, 0.95)) -> dict[str, float]:
    """Quantiles of x keyed as p50, p75, ..."""
    x = np.asarray(x, dtype=float)
    return {f"p{int(round(p * 100))}": float(np.quantile(x, p)) for p in probs}


def cluster_index(labels: np.ndarray) -> list[np.ndarray]:
    """Row indices of each cluster."""
    order = np.argsort(labels, kind="stable")
    sl = labels[order]
    cuts = np.flatnonzero(sl[1:] != sl[:-1]) + 1
    return np.split(order, cuts)


def kish_effective_clusters(labels: np.ndarray) -> float:
    """Kish effective number of clusters (sum n_g)^2 / sum n_g^2."""
    n = np.array([len(g) for g in cluster_index(labels)], dtype=float)
    return float(n.sum() ** 2 / (n**2).sum())


def cluster_bootstrap(labels: np.ndarray, stat_fn: Callable[[np.ndarray], np.ndarray | float],
                      n_boot: int = config.N_BOOT_RUN, seed: int = config.BOOT_SEED) -> np.ndarray:
    """Percentile cluster bootstrap: resample whole clusters with replacement.

    ``stat_fn`` receives the row index of the resampled panel and returns a scalar or vector statistic.
    Returns an array (n_boot, ...) of replicates.
    """
    groups = cluster_index(np.asarray(labels))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        out.append(np.asarray(stat_fn(np.concatenate([groups[i] for i in pick]))))
    return np.array(out)


def percentile_ci(reps: np.ndarray, level: float = config.CI_LEVEL) -> tuple[np.ndarray, np.ndarray]:
    """Equal-tailed percentile interval of bootstrap replicates (along axis 0)."""
    a = (1 - level) / 2
    return np.nanquantile(reps, a, axis=0), np.nanquantile(reps, 1 - a, axis=0)


def es_influence(x: np.ndarray, level: float = config.ES_LEVEL) -> tuple[float, np.ndarray]:
    """ES and its influence function (x - q)^+/level + q - ES, with q the (1-level) quantile."""
    q = np.quantile(x, 1 - level)
    e = es(x, level)
    return e, np.maximum(x - q, 0.0) / level + q - e


def _cluster_se(infl: np.ndarray, sizes: np.ndarray) -> float:
    """Cluster-robust standard error of a mean-zero influence function summed over clusters."""
    sums = np.add.reduceat(infl, np.concatenate([[0], np.cumsum(sizes)[:-1]]))
    return float(np.sqrt((sums**2).sum()) / infl.size)


def es_diff_studentized(a: np.ndarray, b: np.ndarray, labels: np.ndarray, n_boot: int = config.N_BOOT_RUN,
                        seed: int = config.BOOT_SEED, levels: tuple[float, ...] = (0.90, 0.95),
                        level: float = config.ES_LEVEL) -> dict:
    """ES10(a) - ES10(b) on paired episodes with studentized and percentile paired cluster-bootstrap intervals.

    The pivot t* = (theta* - theta_hat)/se* uses a cluster-robust influence-function standard error recomputed on
    every resample (paper Sec. 4: studentized intervals primary, percentile as sensitivity).
    """
    a, b, labels = map(np.asarray, (a, b, labels))
    groups = cluster_index(labels)
    theta = es(a, level) - es(b, level)

    def one(idx_groups: list[np.ndarray]) -> tuple[float, float]:
        idx = np.concatenate(idx_groups)
        ea, ia = es_influence(a[idx], level)
        eb, ib = es_influence(b[idx], level)
        return ea - eb, _cluster_se(ia - ib, np.array([len(g) for g in idx_groups]))

    _, infl_a = es_influence(a, level)
    _, infl_b = es_influence(b, level)
    se_hat = _cluster_se((infl_a - infl_b)[np.concatenate(groups)], np.array([len(g) for g in groups]))
    rng = np.random.default_rng(seed)
    th, se = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        th[i], se[i] = one([groups[j] for j in pick])
    t = (th - theta) / np.where(se > 0, se, np.nan)
    out = {"estimate": theta, "se": se_hat, "n_clusters": len(groups)}
    for lv in levels:
        al = (1 - lv) / 2
        qlo, qhi = np.nanquantile(t, [al, 1 - al])
        out[f"stud_{int(lv * 100)}"] = (theta - qhi * se_hat, theta - qlo * se_hat)
        out[f"pct_{int(lv * 100)}"] = tuple(np.nanquantile(th, [al, 1 - al]))
    return out


def five_state(ci90: tuple[float, float], ci95: tuple[float, float], delta: float) -> str:
    """Five-state verdict rule (paper Sec. 4): equivalent / equivalent-and-nonzero / nonzero-not-beyond / beyond / inconclusive."""
    inside90 = ci90[0] > -delta and ci90[1] < delta
    excl0_95 = ci95[0] > 0 or ci95[1] < 0
    beyond = ci90[0] > delta or ci90[1] < -delta
    if inside90 and not excl0_95:
        return "equivalent"
    if inside90 and excl0_95:
        return "equivalent-and-nonzero"
    if beyond:
        return "beyond"
    if excl0_95:
        return "nonzero-not-beyond"
    return "inconclusive"


WEBB_WEIGHTS = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])  # Webb (2023) six-point


def wild_cluster_ci(values: np.ndarray, labels: np.ndarray, level: float = 0.90, n_boot: int = 2000,
                    seed: int = config.BOOT_SEED, null: float | None = None) -> tuple[float, float, float]:
    """Wild cluster bootstrap interval of a mean/share with Webb six-point weights.

    Residuals about the sample mean are multiplied by one weight per cluster; returns (mean, lo, hi). With
    fewer than 12 clusters the six-point distribution is the recommended choice (Webb 2023).
    """
    values = np.asarray(values, dtype=float)
    groups = cluster_index(np.asarray(labels))
    mean = values.mean()
    resid_sums = np.array([(values[g] - mean).sum() for g in groups])
    n = values.size
    rng = np.random.default_rng(seed)
    w = rng.choice(WEBB_WEIGHTS, size=(n_boot, len(groups)))
    reps = mean + (w * resid_sums).sum(axis=1) / n
    a = (1 - level) / 2
    return float(mean), float(np.quantile(reps, a)), float(np.quantile(reps, 1 - a))


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation."""
    return float(sst.spearmanr(x, y)[0])
