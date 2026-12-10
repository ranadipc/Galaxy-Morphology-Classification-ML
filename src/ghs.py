"""
GHS -- Geometric Histogram Separation.

The paper's tool for scoring a single measurement *before* any machine learning
gets involved. Plot the histogram of one metric for known ellipticals and for
known spirals; GHS tells you how far apart the two humps sit.

    GHS = 0   the two histograms sit on top of each other -> useless metric
    GHS = 1   they don't overlap at all -> perfect metric

This is how Barchi et al. tune every knob in CyMorph (Section 3.2) and how they
show their metrics beat the 2003 ones (Section 3.3, and their Figs. 3 and 4).

--------------------------------------------------------------------------------
Honest note on the implementation
--------------------------------------------------------------------------------
GHS is defined in Sautter & Barchi (2017), which is a conference abstract we do
not have, and the routine is not in the published CyMorph source. So this is our
reconstruction of it from the description in the paper ("we measure the geometric
distance between the distributions").

We use total variation distance -- one minus the area the two normalised
histograms share:

    GHS = 1 - sum_i min(p_i, q_i)

It has exactly the properties the paper describes (0 for identical, 1 for
disjoint, symmetric, bounded), and it is the standard way to put a number on
"how much do these two histograms overlap".

Because it is a reconstruction, `separation()` also returns two independent
measures of the same thing -- an AUC-based score and the Kolmogorov-Smirnov
statistic. If all three agree on which metric is better, the conclusion doesn't
depend on our guess. Report all three in the writeup.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def _clean_pair(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return a[np.isfinite(a)], b[np.isfinite(b)]


def _tvd(a, b, edges) -> float:
    pa, _ = np.histogram(a, bins=edges)
    pb, _ = np.histogram(b, bins=edges)
    if pa.sum() == 0 or pb.sum() == 0:
        return np.nan
    return float(1.0 - np.minimum(pa / pa.sum(), pb / pb.sum()).sum())


def ghs(a, b, bins: int = 50, clip_percentile: float = 0.5,
        correct_bias: bool = True, n_perm: int = 30,
        seed: int = 0) -> float:
    """Total-variation separation between two samples. See module docstring.

    clip_percentile trims this fraction (in %) off each tail before choosing the
    histogram range, so one wild outlier can't stretch the bins and make two
    genuinely separated distributions look like they overlap.

    --------------------------------------------------------------------------
    The bias problem, and why `correct_bias` exists
    --------------------------------------------------------------------------
    Histogram overlap is badly biased upward at small sample sizes. With 50 bins
    and 150 galaxies per class, each bin holds about 3 counts, so Poisson noise
    alone stops the two histograms matching -- and you measure a separation of
    0.3-0.4 for two samples drawn from THE SAME distribution.

    That matters enormously here, because it means a raw GHS gets *better* as
    you cut your sample down, which is exactly backwards, and it would have made
    our "GHS improves at high K" result an artefact. (We nearly published that
    to ourselves before checking.)

    The fix: shuffle the class labels, recompute, and average. That gives the
    separation attributable purely to noise. Then rescale:

        GHS_corrected = (observed - null) / (1 - null)

    so 0 means "no better than shuffled labels" and 1 still means "perfectly
    separated". Always report the corrected value when comparing samples of
    different sizes.
    """
    a, b = _clean_pair(a, b)
    if len(a) < 10 or len(b) < 10:
        return np.nan

    both = np.concatenate([a, b])
    lo = np.percentile(both, clip_percentile)
    hi = np.percentile(both, 100 - clip_percentile)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.nan

    edges = np.linspace(lo, hi, bins + 1)
    a_c, b_c = np.clip(a, lo, hi), np.clip(b, lo, hi)
    observed = _tvd(a_c, b_c, edges)
    if not correct_bias or not np.isfinite(observed):
        return observed

    rng = np.random.default_rng(seed)
    pool = np.concatenate([a_c, b_c])
    n_a = len(a_c)
    null = np.nanmean([
        _tvd(*np.split(rng.permutation(pool), [n_a]), edges)
        for _ in range(n_perm)])
    if not np.isfinite(null) or null >= 1.0:
        return observed
    return float(np.clip((observed - null) / (1.0 - null), 0.0, 1.0))


def auc_separation(a, b) -> float:
    """Separation from the Mann-Whitney statistic, rescaled to 0-1.

    AUC is the probability that a randomly picked spiral scores higher than a
    randomly picked elliptical. 0.5 means no information; 0 or 1 means perfect.
    We fold it to |2*AUC - 1| so that, like GHS, bigger is always better and the
    direction of the metric doesn't matter.

    Bin-free, so it's a useful sanity check on the histogram-based GHS.
    """
    a, b = _clean_pair(a, b)
    if len(a) < 10 or len(b) < 10:
        return np.nan
    u = stats.mannwhitneyu(a, b, alternative="two-sided").statistic
    auc = u / (len(a) * len(b))
    return float(abs(2 * auc - 1))


def ks_separation(a, b) -> float:
    """Kolmogorov-Smirnov statistic: the biggest gap between the two cumulative
    distributions. Another bin-free cross-check."""
    a, b = _clean_pair(a, b)
    if len(a) < 10 or len(b) < 10:
        return np.nan
    return float(stats.ks_2samp(a, b).statistic)


def separation(a, b, bins: int = 50) -> dict:
    """Every separation measure at once.

    Report `ghs` as the headline (it is the paper's quantity), but always look
    at `auc_sep` too: it is bin-free and unbiased, so if the two ever disagree,
    trust `auc_sep`.
    """
    return {
        "ghs": ghs(a, b, bins=bins, correct_bias=True),
        "ghs_raw": ghs(a, b, bins=bins, correct_bias=False),
        "auc_sep": auc_separation(a, b),
        "ks": ks_separation(a, b),
        "n_a": int(np.isfinite(np.asarray(a, float)).sum()),
        "n_b": int(np.isfinite(np.asarray(b, float)).sum()),
    }


def score_features(df, feature_cols, label_col="y2", pos=0, neg=1,
                   bins: int = 50):
    """GHS for every feature in a table, sorted best first.

    By default compares class 0 (elliptical) against class 1 (spiral), which is
    the comparison the paper uses for all its tuning.
    """
    import pandas as pd

    a_mask = df[label_col] == pos
    b_mask = df[label_col] == neg
    rows = []
    for col in feature_cols:
        if col not in df.columns:
            continue
        res = separation(df.loc[a_mask, col], df.loc[b_mask, col], bins=bins)
        res["feature"] = col
        rows.append(res)
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values("ghs", ascending=False).reset_index(drop=True)
        out = out[["feature", "ghs", "ghs_raw", "auc_sep", "ks", "n_a", "n_b"]]
    return out
