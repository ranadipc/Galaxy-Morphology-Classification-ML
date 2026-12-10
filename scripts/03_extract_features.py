"""
Measure C, A, S, H, G2 (and the classic CAS versions) for every galaxy.

This is the expensive step -- it reads 2.7 GB of images and does real image
processing on each one. It runs in parallel across CPU cores and saves the
result to a small CSV, so everything downstream is instant.

Run:  python -m scripts.03_extract_features
      python -m scripts.03_extract_features --limit 500     (quick test)
      python -m scripts.03_extract_features --workers 8

Out:  data/processed/features.csv    one row per galaxy, ~15 columns
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import config, cymorph, dataset

# Filled in by main() before workers start, so each worker inherits them.
PARAMS: dict = {}


def load_best_params(source="render") -> dict:
    """Use the GHS-optimised parameters if script 02 has been run, else defaults."""
    suffix = "" if source == "render" else f"_{source}"
    path = config.TABLES / f"best_parameters{suffix}.json"
    if path.exists():
        with open(path) as f:
            best = json.load(f)
        print(f"using GHS-optimised parameters from {path.name}:")
        for k, v in best.items():
            print(f"    {k} = {v}")
        return best
    print("WARNING: results/tables/best_parameters.json not found.")
    print("         Falling back to the authors' published defaults.")
    print("         Run scripts/02_optimise_parameters.py first for best results.")
    return {}


def measure_one(args):
    """Measure a single galaxy. Runs inside a worker process."""
    gid, img, fwhm = args
    p = PARAMS
    try:
        res = cymorph.measure(
            img,
            detect_thresh=p.get("detect_thresh", 2.0),
            butter_degree=p.get("butter_degree"),
            entropy_bins=p.get("entropy_bins"),
            conc_p=(p["conc_p1"], p["conc_p2"]) if "conc_p1" in p else None,
            fwhm_px=fwhm,
            g2_params={k: p[f"g2_{k}"] for k in ("mtol", "ftol", "presmooth")
                       if f"g2_{k}" in p},
        )
    except Exception as exc:                     # never let one bad galaxy kill the run
        res = {"error": 99, "exception": repr(exc)[:120]}
    res["index"] = int(gid)
    return res


def init_worker(params):
    global PARAMS
    PARAMS = params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="only process the first N galaxies (for testing)")
    ap.add_argument("--workers", type=int,
                    default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--chunk", type=int, default=256,
                    help="images held in RAM at once")
    ap.add_argument("--out", default=None)
    ap.add_argument("--source", choices=["render", "fits"], default="render",
                    help="'render' = Galaxy10 8-bit images; "
                         "'fits' = real linear flux from scripts/00_download_fits")
    args = ap.parse_args()

    params = load_best_params(args.source)

    df = dataset.load_metadata().dropna(subset=["cls"])
    if args.limit:
        df = df.groupby("cls", group_keys=False).head(
            max(args.limit // df["cls"].nunique(), 1))
    indices = np.sort(df["index"].to_numpy())
    fwhm_by_idx = df.set_index("index")["psf_fwhm_px"].to_dict()

    print(f"\nmeasuring {len(indices)} galaxies on {args.workers} workers "
          f"(chunks of {args.chunk})")
    t0 = time.time()
    rows = []

    with ProcessPoolExecutor(max_workers=args.workers,
                             initializer=init_worker,
                             initargs=(params,)) as pool:
        for block, imgs in dataset.iter_images(indices, band="r",
                                              chunk=args.chunk,
                                              source=args.source):
            payload = [(int(g), im, fwhm_by_idx[int(g)])
                       for g, im in zip(block, imgs)]
            rows.extend(pool.map(measure_one, payload, chunksize=8))

            done = len(rows)
            rate = done / (time.time() - t0)
            eta = (len(indices) - done) / rate if rate > 0 else 0
            print(f"  {done:6d}/{len(indices)}  {rate:5.1f} gal/s  "
                  f"eta {eta/60:4.1f} min", flush=True)

    feats = pd.DataFrame(rows)
    out = df.merge(feats, on="index", how="left")

    from pathlib import Path
    suffix = "" if args.source == "render" else f"_{args.source}"
    path = (Path(args.out) if args.out
            else config.DATA_PROC / f"features{suffix}.csv")
    out.to_csv(path, index=False)

    # ------------------------------------------------------------ report
    dt = time.time() - t0
    print(f"\ndone in {dt/60:.1f} min  ({len(indices)/dt:.1f} galaxies/s)")
    print(f"saved -> {path}")

    print("\nerror flags (0 = measured successfully):")
    codes = {0: "ok", 1: "too crowded", 2: "no galaxy found",
             3: "Petrosian radius did not converge", 4: "stamp too small",
             99: "exception"}
    for code, n in out["error"].value_counts().sort_index().items():
        print(f"  {int(code)}  {codes.get(int(code), '?'):35s} {n:6d}  "
              f"({100*n/len(out):.1f}%)")

    good = out[out["error"] == 0]
    print(f"\nusable measurements: {len(good)} / {len(out)} "
          f"({100*len(good)/len(out):.1f}%)")

    print("\nfeature summary (measured galaxies only):")
    cols = config.FEATURES_CYMORPH + config.FEATURES_CLASSIC + ["Rp", "K"]
    print(good[cols].describe().T[["count", "mean", "std", "min", "50%", "max"]]
          .to_string(float_format=lambda v: f"{v:9.3f}"))

    print("\nmedian value per class -- a first look at whether the metrics work:")
    print(good.groupby("cls")[config.FEATURES_CYMORPH + ["K"]].median()
          .to_string(float_format=lambda v: f"{v:8.3f}"))

    print(f"\nK (resolution) distribution: "
          f"min={good['K'].min():.0f}  median={good['K'].median():.0f}  "
          f"max={good['K'].max():.0f}")
    print("  Barchi's SDSS sample spanned K = 5 to ~20. Our DECaLS cutouts are")
    print("  far better resolved, so a direct K-cut comparison is not possible.")
    print("  scripts/06_resolution.py degrades our images to reach their K range.")


if __name__ == "__main__":
    main()
