"""
Look at the data before touching a model.

Produces:
  results/figures/class_examples.png    a grid of real galaxies, one row per class
  results/figures/class_balance.png     how many of each class we have
  results/tables/class_counts.csv       the same numbers, as a table
  results/figures/preprocessing.png     what our pipeline does to one galaxy,
                                        step by step

That last figure is the one to show the prof: it proves the preprocessing works,
and it makes the whole method legible in a single picture.

Run:  python -m scripts.01_explore_data
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config, cymorph, dataset


def stretch(img, lo=1, hi=99.5):
    """Rescale an image for display so faint structure is actually visible."""
    img = np.asarray(img, float)
    a, b = np.percentile(img, lo), np.percentile(img, hi)
    if b <= a:
        return np.zeros_like(img)
    return np.clip((img - a) / (b - a), 0, 1)


def fig_class_examples(df, n=6):
    """A grid of real galaxies: our three classes, plus the ones we drop."""
    groups = [("E", "Elliptical (E)"), ("S", "Unbarred spiral (S)"),
              ("SB", "Barred spiral (SB)")]
    dropped = df[df["cls"].isna()]["galaxy10_class"].unique()
    extra = [(c, f"DROPPED: {config.GALAXY10_CLASSES[c]}")
             for c in sorted(dropped)]

    rows = len(groups) + len(extra)
    fig, axes = plt.subplots(rows, n, figsize=(1.7 * n, 1.8 * rows))
    rng = np.random.default_rng(config.RANDOM_SEED)

    for r, (key, title) in enumerate(groups + extra):
        if isinstance(key, str):
            pool = df[df["cls"] == key]["index"].to_numpy()
        else:
            pool = df[df["galaxy10_class"] == key]["index"].to_numpy()
        picks = np.sort(rng.choice(pool, size=min(n, len(pool)), replace=False))
        imgs = dataset.load_images(picks, band=None)      # colour, for looks
        for c in range(n):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(imgs):
                ax.imshow(stretch(imgs[c]))
            if c == 0:
                ax.set_title(f"{title}  (n={len(pool)})", loc="left",
                             fontsize=9, color="#333")
    fig.suptitle("Galaxy10 DECaLS -- how the 10 native classes fold into "
                 "Barchi's E / S / SB scheme", fontsize=12)
    fig.tight_layout()
    out = config.FIGURES / "class_examples.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"  -> {out}")


def fig_class_balance(df):
    """Bar chart of class counts, before and after our mapping."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    native = df["galaxy10_class"].value_counts().sort_index()
    axes[0].bar([config.GALAXY10_CLASSES[i] for i in native.index], native.values,
                color=["#888" if config.CLASS_MAPS[config.ACTIVE_CLASS_MAP].get(i) is None
                       else "#4477aa" for i in native.index])
    axes[0].set_title("Galaxy10 native classes\n(grey = dropped by our mapping)")
    axes[0].tick_params(axis="x", rotation=70, labelsize=7)
    axes[0].set_ylabel("galaxies")

    three = df["cls"].value_counts().reindex(["E", "S", "SB"])
    axes[1].bar(three.index, three.values, color=["#cc3311", "#4477aa", "#228833"])
    for i, v in enumerate(three.values):
        axes[1].text(i, v, f"{v}\n{100*v/three.sum():.0f}%", ha="center",
                     va="bottom", fontsize=9)
    axes[1].set_title("Three-class problem (E / S / SB)")
    axes[1].set_ylim(0, three.max() * 1.25)

    two = df["y2"].value_counts().reindex([0.0, 1.0])
    axes[2].bar(config.CLASS_NAMES_2, two.values, color=["#cc3311", "#4477aa"])
    for i, v in enumerate(two.values):
        axes[2].text(i, v, f"{v}\n{100*v/two.sum():.0f}%", ha="center",
                     va="bottom", fontsize=9)
    axes[2].set_title("Two-class problem (E vs S)")
    axes[2].set_ylim(0, two.max() * 1.25)

    fig.suptitle("Class balance. NOTE: Galaxy10 is curated, so it is far more "
                 "balanced than Barchi's 87%/13% SDSS sample.", fontsize=11)
    fig.tight_layout()
    out = config.FIGURES / "class_balance.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"  -> {out}")


def fig_preprocessing(df, detect_thresh=2.0):
    """Walk one elliptical and one spiral through every preprocessing step."""
    rng = np.random.default_rng(7)
    picks, titles = [], []
    for key in ("E", "S", "SB"):
        pool = df[df["cls"] == key]["index"].to_numpy()
        picks.append(int(rng.choice(pool)))
        titles.append(key)
    imgs = dataset.load_images(np.sort(picks), band="r")
    order = np.argsort(picks)
    imgs = imgs[np.argsort(order)]

    steps = ["r-band input", "detected sources", "neighbours erased",
             "segmentation mask", "segmented stamp", "blurred (Butterworth)"]
    fig, axes = plt.subplots(len(picks), len(steps),
                             figsize=(2.2 * len(steps), 2.4 * len(picks)))

    for r, (gi, img, ttl) in enumerate(zip(picks, imgs, titles)):
        im = img.astype(float)
        primary, others, sky, other_labels = cymorph.segment(im, detect_thresh)
        cleaned = cymorph.clean(im, others, sky)
        mom = cymorph.moments(cleaned, primary)
        rp, radii, acc = cymorph.petrosian_radius(cleaned, mom["cx"], mom["cy"], sky)
        half = min(int(np.ceil(2.5 * max(rp, 5))), min(im.shape) // 2 - 1)
        sub = cymorph.recentre(cleaned - sky, mom["cx"], mom["cy"], half)
        msk = cymorph.recentre(primary.astype(float), mom["cx"], mom["cy"], half) > 0.5
        seg = sub * msk
        blurred = cymorph.butterworth_smooth(seg, max(mom["max_rad"], rp))

        panels = [im, (primary | others).astype(float), cleaned,
                  primary.astype(float), seg, blurred]
        for c, (ax, p) in enumerate(zip(axes[r], panels)):
            ax.imshow(stretch(p), cmap="gray")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(steps[c], fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{ttl}\nRp={rp:.0f}px  K={cymorph.resolution_K(rp):.0f}",
                              fontsize=8)

    fig.suptitle("CyMorph preprocessing, step by step "
                 "(Barchi et al. Section 3: stamp -> remove neighbours -> segment)",
                 fontsize=12)
    fig.tight_layout()
    out = config.FIGURES / "preprocessing.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"  -> {out}")


def main():
    df = dataset.load_metadata()
    print(f"Galaxy10 DECaLS: {len(df)} galaxies, 256x256x3 (g, r, z)")
    print(f"pixel scale: {df['pxscale'].value_counts().to_dict()} arcsec/px")
    print(f"redshift available for {df['redshift'].notna().sum()} galaxies; "
          f"{df['in_paper_z'].sum()} fall in the paper's 0.03 < z < 0.1 window\n")

    summary = dataset.class_summary(df)
    print("After folding into Barchi's scheme "
          f"(map = '{config.ACTIVE_CLASS_MAP}'):")
    print(summary.to_string(index=False))
    summary.to_csv(config.TABLES / "class_counts.csv", index=False)

    usable = df["cls"].notna().sum()
    print(f"\nusable: {usable} / {len(df)}  "
          f"({len(df) - usable} dropped: Disturbed, Merging, Edge-on)")
    print(f"two-class imbalance: "
          f"{100 * (df['y2'] == 1).sum() / usable:.0f}% spiral / "
          f"{100 * (df['y2'] == 0).sum() / usable:.0f}% elliptical")
    print("  (Barchi's SDSS sample was 87% / 13% -- ours is far more balanced,\n"
          "   because Galaxy10 was curated. We recreate their imbalance\n"
          "   artificially in scripts/05_imbalance.py.)\n")

    print("figures:")
    fig_class_balance(df)
    fig_class_examples(df)
    fig_preprocessing(df.dropna(subset=["cls"]))


if __name__ == "__main__":
    main()
