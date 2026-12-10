"""
Reproduce Section 3.2 of the paper: tune every CyMorph knob by GHS.

The paper's method, which we copy exactly:

  1. Take a balanced sample -- 1000 ellipticals and 1000 spirals.
  2. Pick one parameter. Try every value in a range, recompute the metric, and
     score how well it separates the two classes (GHS).
  3. Keep the value that scores highest. Move to the next parameter.

This is deliberately "one variable at a time" rather than a joint search, which
is what the paper does and says it does.

Why not just copy their published constants: our images are DECaLS 8-bit
renderings, not SDSS calibrated FITS, and our stamps are cut differently. A
parameter tuned for their pixels is not optimal for ours. Rerunning their
procedure on our data is the faithful thing to do; copying their numbers would
not be.

Structure: each worker process handles whole galaxies and evaluates every trial
value for that galaxy, so the expensive shared preprocessing happens once and
all 16 cores stay busy.

Run:  python -m scripts.02_optimise_parameters
      python -m scripts.02_optimise_parameters --n 400        (quick check)
Out:  results/tables/optimisation_*.csv
      results/tables/best_parameters.json
      results/figures/optimisation.png
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, cymorph, dataset, ghs

BINS = 50

# ---------------------------------------------------------------- search grids
#
# Where the paper states a range (Table 2) we cover it. Where our first run put
# the optimum ON the edge of the paper's range, we extend beyond it -- an
# optimum at the boundary means the search has not converged, and reporting it
# would be reporting an artefact of the grid rather than a result.
GRID_THRESH = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0]
GRID_R1 = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
GRID_R2 = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
GRID_BUTTER = [0.005, 0.01, 0.02, 0.04, 0.06, 0.09, 0.12, 0.18, 0.25, 0.35,
               0.5, 0.65, 0.8, 0.9]
GRID_BINS = [16, 32, 50, 75, 100, 125, 150, 175, 200, 250]
GRID_PRESMOOTH = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
GRID_MTOL = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
GRID_FTOL = [0.04, 0.10, 0.20, 0.40, 0.80]

# The paper's own reported GHS values, for direct comparison.
PAPER_GHS = {"C": 0.84, "A": 0.83, "S": 0.92, "H": 0.87, "G2": 0.90}


# ============================================================ worker functions
def prep_one(img, fwhm, thresh):
    """Everything that does not depend on the metric-specific parameters."""
    im = img.astype(float)
    primary, others, sky, other_labels = cymorph.segment(im, thresh)
    if primary.sum() < 30:
        return None
    cleaned = cymorph.clean(im, others, sky)
    mom = cymorph.moments(cleaned, primary)
    if not mom:
        return None
    rp, radii, acc = cymorph.petrosian_radius(cleaned, mom["cx"], mom["cy"], sky)
    if rp <= 1.0:
        return None
    if cymorph.count_close_neighbours(other_labels, mom["cx"], mom["cy"], rp,
                                      mom["area_px"]) > 5:
        return None
    half = min(int(np.ceil(2.5 * rp)), min(im.shape) // 2 - 1)
    if half < 8:
        return None
    sub = cymorph.recentre(cleaned - sky, mom["cx"], mom["cy"], half)
    msk = cymorph.recentre(primary.astype(float), mom["cx"], mom["cy"], half) > 0.5
    if msk.sum() < 30:
        return None
    return {"seg": sub * msk, "mask": msk, "rp": rp, "radii": radii, "acc": acc,
            "max_rad": max(mom["max_rad"], rp), "fwhm": fwhm}


def scan_threshold(args):
    """Asymmetry at every detection threshold. The paper notes A depends only on
    the threshold, so this is the right metric to tune it with."""
    img, fwhm = args
    out = []
    for th in GRID_THRESH:
        p = prep_one(img, fwhm, th)
        try:
            out.append(cymorph.asymmetry(p["seg"], p["mask"], p["fwhm"])
                       if p else np.nan)
        except Exception:
            out.append(np.nan)
    return out


def scan_rest(args):
    """Every other parameter, at the already-chosen best threshold."""
    img, fwhm, thresh = args
    p = prep_one(img, fwhm, thresh)
    n_conc = len(GRID_R1) * len(GRID_R2)
    n_g2t = len(GRID_MTOL) * len(GRID_FTOL)
    if p is None:
        return {"conc": [np.nan] * n_conc,
                "butter": [np.nan] * len(GRID_BUTTER),
                "bins": [np.nan] * len(GRID_BINS),
                "presmooth": [np.nan] * len(GRID_PRESMOOTH),
                "g2tol": [np.nan] * n_g2t}

    def safe(fn):
        try:
            v = fn()
            return v if np.isfinite(v) else np.nan
        except Exception:
            return np.nan

    conc = [safe(lambda r1=r1, r2=r2: cymorph.concentration(
        p["radii"], p["acc"], p["rp"], r1, r2))
        for r1 in GRID_R1 for r2 in GRID_R2]

    butter = [safe(lambda c=c: cymorph.smoothness(
        p["seg"], p["mask"], p["max_rad"], p["fwhm"], degree=c))
        for c in GRID_BUTTER]

    bins = [safe(lambda b=b: cymorph.entropy(p["seg"], p["mask"], bins=b))
            for b in GRID_BINS]

    presmooth = [safe(lambda s=s: cymorph.g2_gradient_pattern(
        p["seg"], p["mask"], presmooth=s)) for s in GRID_PRESMOOTH]

    g2tol = [safe(lambda m=m, f=f: cymorph.g2_gradient_pattern(
        p["seg"], p["mask"], mtol=m, ftol=f, presmooth=3.0))
        for m in GRID_MTOL for f in GRID_FTOL]

    return {"conc": conc, "butter": butter, "bins": bins,
            "presmooth": presmooth, "g2tol": g2tol}


# ============================================================ scoring
def score_column(values, labels, value_label):
    """GHS for one column of measurements."""
    values = np.asarray(values, float)
    ok = np.isfinite(values)
    res = ghs.separation(values[ok & (labels == 0)], values[ok & (labels == 1)],
                         bins=BINS)
    res["value"] = value_label
    res["n_valid"] = int(ok.sum())
    return res


def report(table, name, paper_key=None, fmt=str):
    for _, r in table.iterrows():
        print(f"    {fmt(r['value']):>12s}   GHS={r['ghs']:.3f}   "
              f"AUC-sep={r['auc_sep']:.3f}   n={int(r['n_valid'])}")
    best = table.loc[table["ghs"].idxmax()]
    line = f"  BEST {name} = {best['value']}   GHS={best['ghs']:.3f}"
    if paper_key:
        line += f"   [paper reported {PAPER_GHS[paper_key]:.2f}]"
    print(line)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="galaxies per class")
    ap.add_argument("--workers", type=int,
                    default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--source", choices=["render", "fits"], default="render",
                    help="which images to tune on; parameters differ between them")
    args = ap.parse_args()

    t_start = time.time()

    # ---------------------------------------------------------------- sample
    df = dataset.load_metadata().dropna(subset=["cls"])
    rng = np.random.default_rng(config.RANDOM_SEED)
    picks = []
    for y in (0, 1):
        pool = df[df["y2"] == y]["index"].to_numpy()
        picks.append(rng.choice(pool, size=min(args.n, len(pool)), replace=False))
    idx = np.sort(np.concatenate(picks))

    meta = df.set_index("index")
    labels = meta.loc[idx, "y2"].to_numpy().astype(int)
    fwhm = meta.loc[idx, "psf_fwhm_px"].to_numpy()

    print(f"sample: {(labels == 0).sum()} elliptical + {(labels == 1).sum()} spiral"
          f"   (the paper used 1000 + 1000)")
    print(f"loading {args.source} images ...", flush=True)
    imgs = dataset.load_any(idx, band="r", source=args.source)
    if args.source == "fits":
        keep = np.array([im.any() for im in imgs])
        print(f"  {keep.sum()}/{len(keep)} galaxies have a FITS cutout")
        imgs, labels, fwhm, idx = imgs[keep], labels[keep], fwhm[keep], idx[keep]
    print(f"loaded {imgs.shape}, {imgs.nbytes/1e6:.0f} MB")
    print(f"workers: {args.workers}\n")

    results, best = {}, {}

    # ---------------------------------------------------------------- 1. threshold
    print("[1/6] DETECT_THRESH -- segmentation threshold in sigma")
    print("      (scored on Asymmetry; the paper notes A depends only on this)")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(scan_threshold, list(zip(imgs, fwhm)), chunksize=8))
    arr = np.array(rows, dtype=float)              # (n_galaxies, n_thresholds)
    tab = pd.DataFrame([score_column(arr[:, i], labels, th)
                        for i, th in enumerate(GRID_THRESH)])
    results["detect_thresh"] = tab
    b = report(tab, "detect_thresh", "A", lambda v: f"{v:.1f}")
    best["detect_thresh"] = float(b["value"])
    print(f"      elapsed {time.time()-t_start:.0f}s\n")

    # ---------------------------------------------------------------- 2-6. the rest
    print("[2/6] everything else, at the chosen threshold "
          f"({best['detect_thresh']})")
    payload = [(im, fw, best["detect_thresh"]) for im, fw in zip(imgs, fwhm)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        out = list(pool.map(scan_rest, payload, chunksize=4))
    print(f"      elapsed {time.time()-t_start:.0f}s\n")

    def stack(key):
        return np.array([o[key] for o in out], dtype=float)

    # --- concentration
    print("[3/6] Concentration -- outer/inner flux fractions R1 / R2")
    arr = stack("conc")
    combos = [(r1, r2) for r1 in GRID_R1 for r2 in GRID_R2]
    tab = pd.DataFrame([score_column(arr[:, i], labels, f"{r1:.2f}/{r2:.2f}")
                        for i, (r1, r2) in enumerate(combos)])
    tab["R1"] = [c[0] for c in combos]
    tab["R2"] = [c[1] for c in combos]
    results["concentration"] = tab
    top = tab.loc[tab["ghs"].idxmax()]
    print(f"  BEST R1/R2 = {top['R1']:.2f}/{top['R2']:.2f}   "
          f"GHS={top['ghs']:.3f}   [paper reported 0.75/0.35, GHS 0.84]")
    best["conc_p1"], best["conc_p2"] = float(top["R1"]), float(top["R2"])
    print()

    # --- smoothness
    print("[4/6] Smoothness -- Butterworth cutoff fraction c")
    arr = stack("butter")
    tab = pd.DataFrame([score_column(arr[:, i], labels, c)
                        for i, c in enumerate(GRID_BUTTER)])
    results["smoothness"] = tab
    b = report(tab, "butter_degree", "S", lambda v: f"{v:.2f}")
    best["butter_degree"] = float(b["value"])
    print()

    # --- entropy
    print("[5/6] Entropy -- number of histogram bins")
    arr = stack("bins")
    tab = pd.DataFrame([score_column(arr[:, i], labels, b_)
                        for i, b_ in enumerate(GRID_BINS)])
    results["entropy"] = tab
    b = report(tab, "entropy_bins", "H", lambda v: f"{int(v)}")
    best["entropy_bins"] = int(b["value"])
    print()

    # --- G2
    print("[6/6] G2 -- gradient pre-smoothing, then the tolerances")
    arr = stack("presmooth")
    tab = pd.DataFrame([score_column(arr[:, i], labels, s)
                        for i, s in enumerate(GRID_PRESMOOTH)])
    results["g2_presmooth"] = tab
    b = report(tab, "g2_presmooth", "G2", lambda v: f"{v:.1f}")
    best["g2_presmooth"] = float(b["value"])

    arr = stack("g2tol")
    combos = [(m, f) for m in GRID_MTOL for f in GRID_FTOL]
    tab = pd.DataFrame([score_column(arr[:, i], labels, f"{m:.2f}/{f:.2f}")
                        for i, (m, f) in enumerate(combos)])
    tab["mtol"] = [c[0] for c in combos]
    tab["ftol"] = [c[1] for c in combos]
    results["g2_tol"] = tab
    top = tab.loc[tab["ghs"].idxmax()]
    print(f"  BEST mtol/ftol = {top['mtol']:.2f}/{top['ftol']:.2f}   "
          f"GHS={top['ghs']:.3f}   [paper reported G2 GHS 0.90]")
    best["g2_mtol"], best["g2_ftol"] = float(top["mtol"]), float(top["ftol"])

    # ---------------------------------------------------------------- save
    suffix = "" if args.source == "render" else f"_{args.source}"
    for name, table in results.items():
        table.to_csv(config.TABLES / f"optimisation_{name}{suffix}.csv", index=False)
    with open(config.TABLES / f"best_parameters{suffix}.json", "w") as f:
        json.dump(best, f, indent=2)

    print("\n" + "=" * 74)
    print(f"BEST PARAMETERS  ->  results/tables/best_parameters{suffix}.json")
    print("=" * 74)
    print(json.dumps(best, indent=2))

    print("\nBest GHS achieved per metric, against the paper:")
    summary = {
        "A": results["detect_thresh"]["ghs"].max(),
        "C": results["concentration"]["ghs"].max(),
        "S": results["smoothness"]["ghs"].max(),
        "H": results["entropy"]["ghs"].max(),
        "G2": max(results["g2_presmooth"]["ghs"].max(),
                  results["g2_tol"]["ghs"].max()),
    }
    print(f"  {'metric':8s}{'ours':>8s}{'paper':>8s}{'diff':>8s}")
    for k in ("C", "A", "S", "H", "G2"):
        print(f"  {k:8s}{summary[k]:8.3f}{PAPER_GHS[k]:8.3f}"
              f"{summary[k]-PAPER_GHS[k]:+8.3f}")
    pd.DataFrame([{"metric": k, "ours": v, "paper": PAPER_GHS[k]}
                  for k, v in summary.items()]).to_csv(
        config.TABLES / f"optimisation_summary{suffix}.csv", index=False)

    plot(results, suffix)
    print(f"\ndone in {(time.time()-t_start)/60:.1f} min")


def plot(results, suffix=""):
    """One panel per parameter -- our version of the paper's Fig. 2."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    simple = [("detect_thresh", "DETECT_THRESH  [sigma]"),
              ("smoothness", "Butterworth cutoff  c"),
              ("entropy", "Entropy bins"),
              ("g2_presmooth", "G2 pre-smoothing sigma  [px]")]

    for ax, (key, title) in zip(axes.ravel(), simple):
        t = results[key]
        ax.plot(t["value"].astype(float), t["ghs"], "o-", color="crimson",
                label="GHS")
        ax.plot(t["value"].astype(float), t["auc_sep"], "s--", color="steelblue",
                alpha=0.6, label="AUC-based (cross-check)")
        bi = t["ghs"].idxmax()
        ax.axvline(float(t.loc[bi, "value"]), color="k", ls=":", lw=1)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("separation (higher = better)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

    ax = axes.ravel()[4]
    t = results["concentration"]
    piv = t.pivot_table(index="R2", columns="R1", values="ghs")
    im = ax.imshow(piv.values, cmap="viridis", origin="lower", aspect="auto")
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([f"{v:.2f}" for v in piv.columns], fontsize=7)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([f"{v:.2f}" for v in piv.index], fontsize=7)
    ax.set_xlabel("R1 (outer flux fraction)")
    ax.set_ylabel("R2 (inner flux fraction)")
    ax.set_title("Concentration: GHS over the R1/R2 grid", fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.045)

    ax = axes.ravel()[5]
    t = results["g2_tol"]
    piv = t.pivot_table(index="ftol", columns="mtol", values="ghs")
    im = ax.imshow(piv.values, cmap="viridis", origin="lower", aspect="auto")
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([f"{v:.2f}" for v in piv.columns], fontsize=7)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([f"{v:.2f}" for v in piv.index], fontsize=7)
    ax.set_xlabel("mtol (modulus tolerance)")
    ax.set_ylabel("ftol (phase tolerance)")
    ax.set_title("G2: GHS over the tolerance grid", fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.045)

    fig.suptitle("CyMorph parameter optimisation by GHS  "
                 "(our version of Barchi et al. Fig. 2)", fontsize=13)
    fig.tight_layout()
    out = config.FIGURES / f"optimisation{suffix}.png"
    fig.savefig(out, dpi=140)
    print(f"figure -> {out}")


if __name__ == "__main__":
    main()
