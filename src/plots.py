"""
The figures. Kept in one place so every plot in the project looks the same.

The important one is `ghs_histograms` -- it is a direct visual replica of the
paper's Figs. 3 and 4, and it is the clearest single picture of whether our
reimplementation of CyMorph actually works.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config, ghs

# Elliptical red, spiral blue -- the paper's colour convention, kept so our
# figures can be laid next to theirs.
COLOURS = {"E": "#cc3311", "S": "#4477aa", "SB": "#228833"}


def ghs_histograms(df, features, label_col="y2", title="", fname=None,
                   bins=50, annotate_paper=None):
    """Red/blue histograms with the GHS value on each panel.

    This is the paper's Fig. 3 (classic CAS) and Fig. 4 (CyMorph). Ellipticals
    in red, spirals in blue. The further apart the two humps, the more useful
    the metric -- and GHS is that distance as a number.
    """
    features = [f for f in features if f in df.columns]
    n = len(features)
    ncols = min(n, 3)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.4 * nrows),
                             squeeze=False)

    for ax, feat in zip(axes.ravel(), features):
        a = df.loc[df[label_col] == 0, feat].dropna()
        b = df.loc[df[label_col] == 1, feat].dropna()
        if len(a) < 10 or len(b) < 10:
            ax.set_visible(False)
            continue

        both = np.concatenate([a, b])
        lo, hi = np.percentile(both, 0.5), np.percentile(both, 99.5)
        edges = np.linspace(lo, hi, bins + 1)

        ax.hist(np.clip(a, lo, hi), bins=edges, density=True, alpha=0.6,
                color=COLOURS["E"], label=f"Elliptical (n={len(a)})")
        ax.hist(np.clip(b, lo, hi), bins=edges, density=True, alpha=0.6,
                color=COLOURS["S"], label=f"Spiral (n={len(b)})")

        s = ghs.separation(a, b, bins=bins)
        txt = f"GHS = {s['ghs']:.2f}"
        if annotate_paper and feat in annotate_paper:
            txt += f"\npaper: {annotate_paper[feat]:.2f}"
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=10,
                bbox=dict(fc="white", ec="0.7", alpha=0.9, boxstyle="round"))

        ax.set_xlabel(feat)
        ax.set_ylabel("density")
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(alpha=0.25)

    for ax in axes.ravel()[n:]:
        ax.set_visible(False)

    if title:
        fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    if fname:
        path = config.FIGURES / fname
        fig.savefig(path, dpi=140)
        plt.close(fig)
        print(f"  -> {path}")
        return path
    return fig


def confusion_matrices(results, class_names, title="", fname=None):
    """One confusion-matrix heatmap per model.

    Read it as: rows are the truth, columns are what the model said. Numbers off
    the diagonal are mistakes, and WHICH off-diagonal cell is big tells you what
    kind of mistake -- far more informative than a single accuracy number.
    """
    items = [(k, np.array(v)) for k, v in results.items()]
    n = len(items)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.6), squeeze=False)

    for ax, (name, cm) in zip(axes[0], items):
        norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f"{cm[i, j]}\n{100*norm[i, j]:.0f}%",
                        ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.55 else "black")
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=8)
        ax.set_yticklabels(class_names, fontsize=8)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(name, fontsize=10)

    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    if fname:
        path = config.FIGURES / fname
        fig.savefig(path, dpi=140)
        plt.close(fig)
        print(f"  -> {path}")
        return path
    return fig


def roc_curves(curves, title="", fname=None):
    """ROC curves -- the paper's Fig. 6(a, b).

    Each curve shows the trade-off: to catch more ellipticals you must accept
    more false alarms. A curve hugging the top-left corner is a good model; the
    diagonal is random guessing. AUC is the area underneath.
    """
    fig, ax = plt.subplots(figsize=(6, 5.6))
    for name, (fpr, tpr, auc) in curves.items():
        ax.plot(fpr, tpr, lw=1.8, label=f"{name}  (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="random guess")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title(title or "ROC curves")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if fname:
        path = config.FIGURES / fname
        fig.savefig(path, dpi=140)
        plt.close(fig)
        print(f"  -> {path}")
        return path
    return fig


def feature_pairplot(df, features, label_col="cls", fname=None, sample=2500):
    """Scatter matrix of the five metrics, coloured by class.

    Shows which metrics carry the same information. The paper notes H and G2 are
    strongly correlated ("the greater the Entropy value, the more asymmetric
    gradient patterns"); this figure is where you can see that directly.
    """
    features = [f for f in features if f in df.columns]
    sub = df.dropna(subset=features + [label_col])
    if len(sub) > sample:
        sub = sub.sample(sample, random_state=config.RANDOM_SEED)

    n = len(features)
    fig, axes = plt.subplots(n, n, figsize=(2.1 * n, 2.1 * n))
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            ax.set_xticks([]); ax.set_yticks([])
            if i == j:
                for cls, colour in COLOURS.items():
                    v = sub.loc[sub[label_col] == cls, features[i]]
                    if len(v) > 5:
                        ax.hist(v, bins=35, alpha=0.55, color=colour, density=True)
            else:
                for cls, colour in COLOURS.items():
                    m = sub[label_col] == cls
                    ax.scatter(sub.loc[m, features[j]], sub.loc[m, features[i]],
                               s=2, alpha=0.25, color=colour, linewidths=0)
            if i == n - 1:
                ax.set_xlabel(features[j], fontsize=9)
            if j == 0:
                ax.set_ylabel(features[i], fontsize=9)

    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=k)
               for k, c in COLOURS.items()]
    fig.legend(handles=handles, loc="upper right", fontsize=9)
    fig.suptitle("CyMorph features against each other, coloured by class",
                 fontsize=12)
    fig.tight_layout()
    if fname:
        path = config.FIGURES / fname
        fig.savefig(path, dpi=130)
        plt.close(fig)
        print(f"  -> {path}")
        return path
    return fig


def accuracy_vs_k(table, fname=None, title="", ylabel="Overall Accuracy"):
    """Accuracy as a function of resolution -- the paper's central plot.

    `table` needs columns: K (or K_label), model, and the score column.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, sub in table.groupby("model"):
        sub = sub.sort_values("K")
        ax.plot(sub["K"], sub[ylabel] if ylabel in sub else sub["OA"],
                "o-", ms=5, label=name)
    ax.set_xlabel("K   (galaxy area / PSF area)  -- higher = sharper image")
    ax.set_ylabel(ylabel)
    ax.set_title(title or "Does the classifier survive worse images?")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if fname:
        path = config.FIGURES / fname
        fig.savefig(path, dpi=140)
        plt.close(fig)
        print(f"  -> {path}")
        return path
    return fig
