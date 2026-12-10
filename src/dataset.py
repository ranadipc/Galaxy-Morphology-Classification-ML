"""
Loading Galaxy10 DECaLS and folding its 10 classes into Barchi's E / S / SB scheme.

The file is 2.7 GB, so nothing here loads all the images at once unless you ask
for it. Labels and metadata are tiny and always loaded eagerly.
"""
from __future__ import annotations

import h5py
import numpy as np
import pandas as pd

from . import config

# Galaxy10 DECaLS stores images as (N, 256, 256, 3) in the g, r, z bands.
BAND_INDEX = {"g": 0, "r": 1, "z": 2}


def load_metadata(path=None, class_map: str | None = None) -> pd.DataFrame:
    """Labels + coordinates + redshift for every galaxy, as a table.

    Adds:
      galaxy10_class  the original 0-9 code
      cls             our E / S / SB label (NaN for galaxies we drop)
      y2              0 = elliptical, 1 = spiral        (two-class problem)
      y3              0 = elliptical, 1 = spiral, 2 = barred (three-class)
      in_paper_z      whether it falls in the paper's 0.03 < z < 0.1 window
    """
    path = path or config.GALAXY10
    class_map = class_map or config.ACTIVE_CLASS_MAP
    mapping = config.CLASS_MAPS[class_map]

    with h5py.File(path, "r") as f:
        df = pd.DataFrame({
            "index": np.arange(len(f["ans"])),
            "galaxy10_class": f["ans"][:].astype(int),
            "ra": f["ra"][:],
            "dec": f["dec"][:],
            "redshift": f["redshift"][:],
            "pxscale": f["pxscale"][:],
        })

    df["galaxy10_name"] = df["galaxy10_class"].map(config.GALAXY10_CLASSES)
    df["cls"] = df["galaxy10_class"].map(mapping)
    df["y2"] = df["cls"].map(config.CLASS_CODES_2)
    df["y3"] = df["cls"].map(config.CLASS_CODES_3)
    df["in_paper_z"] = df["redshift"].between(0.03, 0.10)

    # The telescope's blur is a fixed angular size, but the cutouts were made at
    # two different pixel scales, so the blur is a different NUMBER OF PIXELS
    # depending on the galaxy. K has to use the per-galaxy value.
    df["psf_fwhm_px"] = config.PSF_FWHM_ARCSEC / df["pxscale"]

    return df


def load_images(indices, path=None, band: str | None = "r") -> np.ndarray:
    """Pull a set of images out of the HDF5 file.

    band="r" gives the single r-band channel the paper used.
    band=None gives all three (g, r, z) for the colour experiment.
    """
    path = path or config.GALAXY10
    indices = np.asarray(indices)
    order = np.argsort(indices)          # h5py needs ascending, unique indices
    with h5py.File(path, "r") as f:
        raw = f["images"][indices[order]]
    out = np.empty_like(raw)
    out[order] = raw                     # restore the caller's ordering
    if band is None:
        return out
    return out[..., BAND_INDEX[band]]


def iter_images(indices, path=None, band: str | None = "r", chunk: int = 256,
                source: str = "render"):
    """Stream images in chunks, so we never hold the whole file in RAM."""
    indices = np.asarray(indices)
    for start in range(0, len(indices), chunk):
        block = indices[start:start + chunk]
        yield block, load_any(block, band=band, source=source, path=path)


# ============================================================ two image sources
#
# render : Galaxy10's own 8-bit display renderings. Convenient and already
#          downloaded, but the cores are clipped at 255 for 84% of galaxies,
#          so they are not true flux.
# fits   : Legacy Survey cutouts we fetch ourselves (scripts/00_download_fits).
#          Real linear flux in nanomaggies, nothing clipped -- the same kind of
#          data Barchi et al. had.
#
# We measure BOTH and compare. See docs/03-what-we-built.md.

FITS_BAND_INDEX = {"g": 0, "r": 1, "z": 2}


def fits_path(size: int = 256):
    return config.DATA_RAW / f"fits_cutouts_{size}.h5"


def load_fits_index(size: int = 256) -> dict:
    """Map galaxy10 index -> row in the FITS file, for successfully fetched ones."""
    path = fits_path(size)
    if not path.exists():
        return {}
    with h5py.File(path, "r") as f:
        done = f["done"][:]
        gid = f["galaxy10_index"][:]
    ok = np.nonzero(done == 1)[0]
    return {int(g): int(r) for g, r in zip(gid[ok], ok)}


def load_fits_images(indices, band: str | None = "r", size: int = 256,
                     index_map: dict | None = None):
    """Load FITS cutouts for the given galaxy10 indices.

    Returns (found_indices, images). Galaxies that failed to download are
    silently skipped, so always use the returned index list rather than assuming
    the order or length matches what you asked for.
    """
    index_map = load_fits_index(size) if index_map is None else index_map
    wanted = [(int(g), index_map[int(g)]) for g in indices if int(g) in index_map]
    if not wanted:
        return np.array([], dtype=int), np.array([])
    wanted.sort(key=lambda t: t[1])
    gids = np.array([g for g, _ in wanted])
    rows = np.array([r for _, r in wanted])
    with h5py.File(fits_path(size), "r") as f:
        arr = f["images"][rows]
    arr = np.nan_to_num(arr, nan=0.0)
    if band is None:
        return gids, np.transpose(arr, (0, 2, 3, 1))     # (N, H, W, 3)
    return gids, arr[:, FITS_BAND_INDEX[band]]           # (N, H, W)


def load_any(indices, band: str | None = "r", source: str = "render",
             path=None, size: int = 256):
    """Load images from whichever source, aligned to `indices`.

    For source='fits', galaxies that failed to download come back as all-zeros,
    which the CyMorph pipeline will flag as error 2 ("no galaxy found"). That
    keeps array shapes aligned with the caller's index list.
    """
    indices = np.asarray(indices)
    if source == "render":
        return load_images(indices, path=path, band=band)
    if source != "fits":
        raise ValueError(f"unknown source {source!r}")

    found, imgs = load_fits_images(indices, band=band, size=size)
    shape = (size, size) if band else (size, size, 3)
    out = np.zeros((len(indices),) + shape, dtype=np.float32)
    if len(found):
        pos = {int(g): i for i, g in enumerate(found)}
        for i, g in enumerate(indices):
            j = pos.get(int(g))
            if j is not None:
                out[i] = imgs[j]
    return out


def canonical_splits(label_col: str = "y3", fractions=None,
                     seed: int | None = None, force: bool = False) -> pd.DataFrame:
    """The one true train/val/test assignment, fixed per galaxy, computed once.

    WHY THIS HAS TO BE CENTRAL
    --------------------------
    Every pipeline drops a different set of galaxies -- CyMorph cannot measure
    crowded ones, the FITS download missed some, the CNN can use all of them. If
    each script computes its own split over whatever rows it happens to have,
    the resulting test sets are DIFFERENT SETS OF GALAXIES, and any comparison
    between pipelines is meaningless.

    We hit exactly that: comparing traditional ML with the CNN found only 114
    galaxies in common out of ~1,100, because the two splits had been drawn
    independently. The numbers looked plausible, which is what made it dangerous.

    So: compute the split ONCE over the full labelled sample, save it, and have
    everything look it up. A galaxy is in the test set or it isn't, forever,
    regardless of which pipeline is asking.

    Stratified by class, 80/10/10 as in the paper, fixed seed.
    """
    path = config.DATA_PROC / "splits.csv"
    if path.exists() and not force:
        return pd.read_csv(path)

    fractions = fractions or config.SPLIT_FRACTIONS
    seed = config.RANDOM_SEED if seed is None else seed
    rng = np.random.default_rng(seed)

    full = load_metadata().dropna(subset=["cls"]).reset_index(drop=True)
    full["split"] = pd.NA
    f_train, f_val, _ = fractions

    for _, group in full.dropna(subset=[label_col]).groupby(label_col):
        pos = group.index.to_numpy()
        rng.shuffle(pos)
        n = len(pos)
        n_tr, n_va = int(f_train * n), int(f_val * n)
        full.loc[pos[:n_tr], "split"] = "train"
        full.loc[pos[n_tr:n_tr + n_va], "split"] = "val"
        full.loc[pos[n_tr + n_va:], "split"] = "test"

    out = full[["index", "split"]]
    out.to_csv(path, index=False)
    return out


def make_splits(df: pd.DataFrame, label_col: str = "y3",
                fractions=None, seed: int | None = None) -> pd.DataFrame:
    """Attach the canonical split to any table that has an `index` column.

    Always use this rather than splitting locally -- see `canonical_splits`
    for why that matters.
    """
    splits = canonical_splits(label_col=label_col, fractions=fractions, seed=seed)
    df = df.copy()
    if "split" in df.columns:
        df = df.drop(columns=["split"])
    return df.merge(splits, on="index", how="left")


def class_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Counts per class, plus the imbalance ratio -- print this before anything else."""
    rows = []
    for name, sub in df.groupby("cls", dropna=True):
        rows.append({"class": name, "n": len(sub),
                     "frac": len(sub) / df["cls"].notna().sum()})
    out = pd.DataFrame(rows).sort_values("n", ascending=False)
    return out.reset_index(drop=True)
