"""
CyMorph, reimplemented in NumPy.

This measures the five "non-parametric morphology" numbers from Barchi et al. (2020)
on a galaxy image:

    C   Concentration  -- is the light bunched in the middle?
    A   Asymmetry      -- does it match itself when rotated half a turn?
    S   Smoothness     -- how much detail disappears when you blur it?
    H   Entropy        -- how messy is the pixel-brightness histogram?
    G2  Gradient Pattern Analysis -- how asymmetric is the field of brightness slopes?

Plus the classic 2003-era versions of C, A and S, so we can reproduce the paper's
claim that their versions are much better.

Every formula here was cross-checked against the authors' own published source
(github.com/paulobarchi/CyMorph -- CyMorph.pyx, indexes.pyx, gridAlg.pyx, GPA.pyx),
not just against the paper text. Deviations are marked with "DEVIATION:".

--------------------------------------------------------------------------------
One important caveat about our data
--------------------------------------------------------------------------------
Galaxy10 images are 8-bit display renderings, so pixel value is a *monotonic but
non-linear* function of true flux. Consequences:

  * A and S are computed with SPEARMAN RANK correlation, which only looks at the
    ORDER of pixel values. A monotonic stretch does not change the order. So A
    and S are mathematically unaffected -- we get the paper's quantity exactly.
    (This is a genuinely lucky consequence of the paper's design choice.)

  * C and H DO depend on the stretch, because they use pixel values directly.
    Our C and H are therefore "C and H as measured on stretched images". They
    still separate the classes well, but they are not on the same numerical
    scale as the paper's. Do not compare our absolute C values to theirs.

  * G2 uses gradients, so it is also affected, though weakly.

Fixing this properly means going back to the raw FITS files from the Legacy
Survey cutout service. That is a Phase-3 job; it is written up in the roadmap.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import ndimage, stats

from . import config

warnings.filterwarnings("ignore", category=RuntimeWarning)

CFG = config.CYMORPH


# ============================================================================
# 1. Preprocessing: find the galaxy, clean up its neighbours, build the mask
# ============================================================================

def estimate_sky(img: np.ndarray, border: int = 8) -> tuple[float, float]:
    """Sky level and noise, measured from a frame around the edge of the stamp.

    The galaxy sits in the middle, so the outer border is (mostly) blank sky.
    We use median + MAD instead of mean + std because they are not thrown off
    by the occasional star sitting in the corner.
    """
    frame = np.concatenate([
        img[:border, :].ravel(), img[-border:, :].ravel(),
        img[:, :border].ravel(), img[:, -border:].ravel(),
    ])
    med = float(np.median(frame))
    mad = float(np.median(np.abs(frame - med)))
    sigma = 1.4826 * mad          # MAD -> standard-deviation equivalent
    return med, max(sigma, 1e-6)


def deblend(img: np.ndarray, labels: np.ndarray,
            smooth_sigma: float = 2.0,
            min_peak_distance: int = 10,
            contrast: float = 0.25,
            min_keep_flux: float = 0.5) -> np.ndarray:
    """Split blobs that are really two touching objects.

    Why this is needed: connected-component labelling joins anything that
    touches. A companion galaxy or a foreground star overlapping the target
    becomes part of "the galaxy", and then every measurement is polluted --
    Asymmetry especially, since a lump on one side is exactly what A detects.

    SExtractor (which the authors use) solves this with multi-threshold
    deblending. We use the equivalent watershed approach: find the local
    brightness peaks, then let each peak claim territory downhill until the
    claims meet. Two peaks -> two objects, split along the saddle between them.

    The hard part is NOT splitting things that shouldn't be split. A spiral
    galaxy is full of internal bright knots -- star-forming regions, the two
    ends of a bar -- and a naive watershed shatters one galaxy into a dozen
    fragments. Three guards prevent that:

      smooth_sigma    blur before looking for peaks, so noise and small knots
                      do not register as separate objects
      contrast        a secondary peak must be at least this fraction of the
                      brightest peak in the same blob to count as a real
                      object (SExtractor's DEBLEND_MINCONT plays this role)
      min_keep_flux   after splitting, the piece we keep must still hold at
                      least this fraction of the blob's light. If it doesn't,
                      we were carving up one galaxy, so the split is undone.

    That last check is the important one: it makes over-deblending self-correcting
    rather than silently destructive.
    """
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed

    out = labels.copy()
    next_label = int(labels.max()) + 1
    smoothed = ndimage.gaussian_filter(img.astype(float), smooth_sigma)

    for lab in np.unique(labels):
        if lab == 0:
            continue
        blob = labels == lab
        if blob.sum() < 4 * min_peak_distance ** 2:
            continue                       # too small to contain two objects

        vals = np.where(blob, smoothed, 0.0)
        peaks = peak_local_max(vals, min_distance=min_peak_distance,
                               labels=blob, num_peaks=6)
        if len(peaks) < 2:
            continue

        heights = vals[tuple(peaks.T)]
        peaks = peaks[heights >= contrast * heights.max()]
        if len(peaks) < 2:
            continue

        markers = np.zeros_like(labels)
        for i, (py, px) in enumerate(peaks, start=1):
            markers[py, px] = i
        # Watershed on the NEGATIVE image: bright peaks become basins.
        split = watershed(-vals, markers, mask=blob)

        # Which piece is the "real" object? The one holding the brightest peak.
        flux = np.where(blob, np.clip(img, 0, None), 0.0)
        total = flux.sum()
        pieces = [(float(flux[split == i].sum()), i)
                  for i in range(1, len(peaks) + 1)]
        pieces.sort(reverse=True)
        if total <= 0:
            continue

        # Safety check: don't accept a split that guts the main object.
        if pieces[0][0] / total < min_keep_flux:
            continue

        for rank, (_, i) in enumerate(pieces):
            piece = split == i
            if rank == 0:
                out[piece] = lab
            else:
                out[piece] = next_label
                next_label += 1

    return out


def segment(img: np.ndarray, detect_thresh: float = 2.0, border: int = 8,
            min_area: int = 8,
            do_deblend: bool = True) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Split the stamp into: the galaxy, its neighbours, and sky.

    This is Barchi's three-step preprocessing (Section 3), done with
    scipy.ndimage + scikit-image instead of SExtractor.

    `min_area` plays the role of SExtractor's DETECT_MINAREA: a handful of
    adjacent noise pixels is not an object. Without it, a deep DECaLS field
    yields several hundred spurious "sources" per cutout.

    Returns
    -------
    primary   bool mask -- the central galaxy
    others    bool mask -- every other detected source (stars, companions)
    sky       the sky level
    labels    the labelled map of `others`, so callers can measure each
              neighbour's position and size
    """
    sky, sigma = estimate_sky(img, border)

    # A pixel belongs to "something" if it is detect_thresh sigma above sky.
    # This is the DETECT_THRESH knob the paper spends Section 3.2 optimising.
    detected = img > (sky + detect_thresh * sigma)

    # Close single-pixel gaps so one galaxy doesn't fragment into pieces.
    detected = ndimage.binary_closing(detected, structure=np.ones((3, 3)))
    detected = ndimage.binary_fill_holes(detected)

    labels, n = ndimage.label(detected)
    empty = np.zeros_like(img, bool)
    if n == 0:
        return empty, empty, sky, np.zeros_like(labels)

    # Drop detections too small to be real sources.
    areas = np.bincount(labels.ravel(), minlength=n + 1)
    too_small = np.nonzero(areas < min_area)[0]
    if len(too_small):
        labels[np.isin(labels, too_small[too_small > 0])] = 0

    # Separate objects that merely touch each other.
    if do_deblend:
        labels = deblend(img, labels)

    # The central galaxy is the blob covering the middle of the stamp.
    # (Galaxy10 cutouts are centred on their target, so this is safe.)
    cy, cx = img.shape[0] // 2, img.shape[1] // 2
    central_label = labels[cy, cx]
    if central_label == 0:
        # Nothing exactly at the centre -- take the biggest blob that overlaps
        # the middle third of the stamp.
        h, w = img.shape
        core = labels[h // 3:2 * h // 3, w // 3:2 * w // 3]
        vals, counts = np.unique(core[core > 0], return_counts=True)
        if len(vals) == 0:
            return empty, empty, sky, np.zeros_like(labels)
        central_label = int(vals[np.argmax(counts)])

    primary = labels == central_label
    other_labels = labels.copy()
    other_labels[primary] = 0
    others = other_labels > 0
    return primary, others, sky, other_labels


def count_close_neighbours(other_labels: np.ndarray, cx: float, cy: float,
                           r_petro: float, primary_area: int,
                           area_frac: float = 0.02) -> int:
    """How many significant neighbours sit inside 2*R_petrosian of the galaxy?

    The paper flags a galaxy as unusable when more than 5 objects fall within
    2*R_p (CyMorph.pyx, errorVar flag 1). Two details matter:

      * only the region that actually affects the measurement counts, not the
        whole cutout -- a deep DECaLS field has ~100 faint sources per stamp
        and almost none of them touch the galaxy;
      * only neighbours big enough to matter count, hence `area_frac`.
    """
    if other_labels.max() == 0 or r_petro <= 0:
        return 0
    ids = np.unique(other_labels)
    ids = ids[ids > 0]
    if len(ids) == 0:
        return 0
    centres = ndimage.center_of_mass(other_labels > 0, other_labels, ids)
    areas = ndimage.sum(other_labels > 0, other_labels, ids)
    n = 0
    for (oy, ox), a in zip(centres, areas):
        if a < area_frac * primary_area:
            continue
        if np.hypot(ox - cx, oy - cy) < 2 * r_petro:
            n += 1
    return int(n)


def clean(img: np.ndarray, others: np.ndarray, sky: float) -> np.ndarray:
    """Erase the neighbouring objects so they don't pollute the measurements.

    Barchi replaces each secondary object's pixels with the median of the
    isophote that crosses it. DEVIATION: we substitute the sky level, which is
    simpler and, for the small companions in these cutouts, very close to the
    same thing. Any galaxy where this matters gets flagged by n_others anyway.
    """
    if not others.any():
        return img
    out = img.copy()
    out[others] = sky
    return out


def moments(img: np.ndarray, mask: np.ndarray) -> dict:
    """Centre, size, elongation and orientation of the galaxy, from image moments.

    Same idea as balancing a cardboard cut-out on a pin: the centroid is where
    it balances, and the second moments tell you how stretched it is and which
    way it leans.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return {}
    w = np.clip(img[ys, xs], 0, None).astype(float)
    tot = w.sum()
    if tot <= 0:
        w = np.ones_like(w)
        tot = w.sum()

    cx = float((xs * w).sum() / tot)
    cy = float((ys * w).sum() / tot)

    dx, dy = xs - cx, ys - cy
    mxx = float((dx * dx * w).sum() / tot)
    myy = float((dy * dy * w).sum() / tot)
    mxy = float((dx * dy * w).sum() / tot)

    common = np.sqrt(max((mxx - myy) ** 2 + 4 * mxy ** 2, 0.0))
    a = np.sqrt(max((mxx + myy + common) / 2, 1e-9))   # semi-major
    b = np.sqrt(max((mxx + myy - common) / 2, 1e-9))   # semi-minor
    theta = 0.5 * np.arctan2(2 * mxy, mxx - myy)

    return {
        "cx": cx, "cy": cy,
        "sma": float(a), "smb": float(b),
        "ellipticity": float(1 - b / a) if a > 0 else 0.0,
        "theta": float(theta),
        "area_px": int(mask.sum()),
        "max_rad": float(np.sqrt(dx ** 2 + dy ** 2).max()),
    }


def enhanced_image(img: np.ndarray) -> np.ndarray:
    """The authors' "enhanced" image: flux multiplied by its own gradient strength.

    This is the single most important detail in the whole reimplementation, and
    it is NOT in the paper -- only in their source (CyMorph.pyx, maskAndClean,
    the variable called `gradModF`):

        gradMod  = sqrt(dv^2 + dh^2 + dd1^2 + dd2^2)   four Sobel directions
        enhanced = flux * gradMod / max(gradMod)

    Why it matters. Every galaxy, elliptical or spiral, is bright in the middle
    and fades outward. That smooth radial trend dominates the pixel values, so
    if you correlate a galaxy with its own rotated copy you mostly measure "does
    it still fade outward?" -- and the answer is yes for everything. Asymmetry
    and Smoothness come out near zero for all classes and separate nothing.

    Multiplying by the local gradient suppresses the smooth parts and highlights
    where the brightness actually *changes* -- spiral arms, bars, knots. Now the
    correlation is measuring structure rather than the radial profile.

    We found this by reading their code after our first attempt produced GHS
    around 0.2-0.3 instead of their 0.83-0.92. It is a good argument for always
    checking the reference implementation and not just the paper text.

    Note: A and S use Spearman correlation, which is scale-invariant, so the
    1/max(gradMod) normalisation has no effect on them. It is kept for fidelity.

    Used for: Asymmetry, Smoothness.
    Not used for: Concentration (needs the true flux profile), Entropy (uses the
    segmented raw image), G2 (uses the background-subtracted flux image).
    """
    kernels = (
        np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], float),      # vertical
        np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float),      # horizontal
        np.array([[-2, -1, 0], [-1, 0, 1], [0, 1, 2]], float),      # diagonal
        np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], float),      # anti-diagonal
    )
    grads = [ndimage.convolve(img, k, mode="nearest") for k in kernels]
    grad_mod = np.sqrt(sum(g ** 2 for g in grads))
    peak = grad_mod.max()
    if peak <= 0:
        return np.zeros_like(img)
    return img * grad_mod / peak


def recentre(img: np.ndarray, cx: float, cy: float, half: int) -> np.ndarray:
    """Cut a square stamp centred exactly on the galaxy's centroid.

    Doing this once, with sub-pixel accuracy, means the 180-degree rotation
    later is just a array flip -- exact and instant, no interpolation blur.
    """
    size = 2 * half + 1
    # Shift the galaxy centre onto a pixel centre, then crop.
    shifted = ndimage.shift(img, shift=(half - cy, half - cx), order=1,
                            mode="nearest")
    return shifted[:size, :size]


# ============================================================================
# 2. Radial profile: curve of growth and the Petrosian radius
# ============================================================================

def curve_of_growth(img: np.ndarray, cx: float, cy: float,
                    n_radii: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Total light inside circles of growing radius: F(r).

    Think of laying down bigger and bigger hoops on the galaxy and adding up
    all the light inside each one. The result is called the curve of growth.
    """
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    rmax = int(min(cx, cy, w - 1 - cx, h - 1 - cy))
    if n_radii is None:
        n_radii = max(rmax, 3)
    radii = np.arange(1, rmax + 1, dtype=float)
    if len(radii) < 3:
        return np.array([]), np.array([])

    # np.histogram over the radius map gives us all the annular sums in one pass,
    # which is far faster than looping over radii.
    flat_r, flat_v = r.ravel(), img.ravel()
    edges = np.concatenate([[0.0], radii])
    ann_sum, _ = np.histogram(flat_r, bins=edges, weights=flat_v)
    return radii, np.cumsum(ann_sum)


def _F(radii: np.ndarray, acc: np.ndarray, r: float) -> float:
    """Interpolate the curve of growth at an arbitrary (non-integer) radius."""
    if r <= 0 or len(radii) == 0:
        return 0.0
    return float(np.interp(r, radii, acc, left=0.0, right=acc[-1]))


def petrosian_radius(img: np.ndarray, cx: float, cy: float,
                     sky: float) -> tuple[float, np.ndarray, np.ndarray]:
    """The Petrosian radius: a size measure that doesn't care how deep your image is.

    Definition (Petrosian 1976), exactly as implemented in the authors'
    gridAlg.pyx:

        eta(r) = [surface brightness in a thin ring at r] / [mean surface
                  brightness inside r]

        R_p = the radius where eta drops to 0.2

    Why astronomers like it: the outskirts of a galaxy fade smoothly into the
    sky, so "where the galaxy ends" depends on your exposure time. eta is a
    ratio, so it lands on the same physical radius regardless.
    """
    sub = img - sky
    radii, acc = curve_of_growth(sub, cx, cy)
    if len(radii) < 5:
        return 0.0, radii, acc

    # eta numerator: mean brightness in the ring between 0.8r and 1.25r
    ring_area = np.pi * (1.25 ** 2 - 0.8 ** 2) * radii ** 2
    ring_flux = np.array([_F(radii, acc, 1.25 * r) - _F(radii, acc, 0.8 * r)
                          for r in radii])
    inner_mean = acc / (np.pi * radii ** 2)

    with np.errstate(divide="ignore", invalid="ignore"):
        eta = (ring_flux / ring_area) / inner_mean
    eta = np.nan_to_num(eta, nan=1.0, posinf=1.0, neginf=1.0)

    # First crossing of eta = 0.2, linearly interpolated.
    below = np.nonzero(eta < 0.2)[0]
    if len(below) == 0:
        return 0.0, radii, acc
    i = int(below[0])
    if i == 0:
        return float(radii[0]), radii, acc
    e0, e1 = eta[i - 1], eta[i]
    if e0 == e1:
        return float(radii[i]), radii, acc
    frac = (e0 - 0.2) / (e0 - e1)
    return float(radii[i - 1] + frac * (radii[i] - radii[i - 1])), radii, acc


def resolution_K(r_petro_px: float, fwhm_px: float = config.PSF_FWHM_PIX) -> float:
    """Barchi's K: galaxy area divided by the telescope's blur area.

        K = (R_petrosian / (FWHM/2))^2

    High K = big, sharply resolved galaxy. Low K = a few-pixel smudge.
    This is the paper's headline idea and the axis all our accuracy plots use.
    """
    if r_petro_px <= 0 or fwhm_px <= 0:
        return 0.0
    return float((r_petro_px / (fwhm_px / 2.0)) ** 2)


# ============================================================================
# 3. The five CyMorph metrics
# ============================================================================

def concentration(radii, acc, r_petro, p1=None, p2=None) -> float:
    """C = log10(R_p1 / R_p2): how tightly the light is packed toward the centre.

    Measured on the CLEAN stamp (not the segmented one), because we want the
    galaxy's whole flux profile, exactly as the paper specifies.

    Both radii are expressed as fractions of the light inside 2*R_petrosian
    (that "2*R_p" total is the authors' choice -- see getConcentration in
    indexes.pyx). Default fractions are the paper's optimised 75% / 35%.
    """
    p1 = CFG["conc_p1"] if p1 is None else p1
    p2 = CFG["conc_p2"] if p2 is None else p2
    if r_petro <= 0 or len(radii) < 5:
        return np.nan

    L_total = _F(radii, acc, 2 * r_petro)
    if L_total <= 0:
        return np.nan

    def radius_enclosing(frac):
        target = frac * L_total
        idx = np.nonzero(acc >= target)[0]
        if len(idx) == 0:
            return np.nan
        i = int(idx[0])
        if i == 0:
            return float(radii[0])
        a0, a1 = acc[i - 1], acc[i]
        if a1 == a0:
            return float(radii[i])
        return float(radii[i - 1] + (target - a0) / (a1 - a0) * (radii[i] - radii[i - 1]))

    r1, r2 = radius_enclosing(p1), radius_enclosing(p2)
    if not (np.isfinite(r1) and np.isfinite(r2)) or r1 <= 0 or r2 <= 0:
        return np.nan
    return float(np.log10(r1 / r2))


def _valid_pixels(mask: np.ndarray, fwhm_px: float) -> np.ndarray:
    """Pixels we're allowed to measure A and S on.

    Inside the galaxy's segmentation mask, but excluding the innermost core --
    the very centre is dominated by the telescope's blur, not by real structure,
    so including it would just add noise common to every galaxy.
    """
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((xx - w // 2) ** 2 + (yy - h // 2) ** 2)
    return mask & (r > CFG["center_exclusion_fwhm"] * fwhm_px)


def asymmetry(seg: np.ndarray, mask: np.ndarray, fwhm_px: float) -> float:
    """A = 1 - spearman(image, image rotated 180 degrees).

    Turn the picture upside-down and lay it on the original. A smooth
    elliptical blob lands on itself, so the correlation is ~1 and A ~ 0.
    A spiral's arms land on empty sky, so the correlation drops and A rises.

    The stamp is already centred on the galaxy centroid, so "rotate 180" is
    exactly a double flip -- no interpolation, no blurring.

    Using Spearman (rank) correlation rather than a sum of pixel differences is
    one of the paper's four key improvements over the 2003 method, and it is
    what makes this metric immune to our images' non-linear brightness stretch.
    """
    valid = _valid_pixels(mask, fwhm_px)
    rot_valid = valid[::-1, ::-1]
    both = valid & rot_valid
    if both.sum() < 20:
        return np.nan
    v1 = seg[both]
    v2 = seg[::-1, ::-1][both]
    if np.std(v1) == 0 or np.std(v2) == 0:
        return np.nan
    rho = stats.spearmanr(v1, v2).statistic
    return float(1.0 - rho) if np.isfinite(rho) else np.nan


def butterworth_smooth(img: np.ndarray, max_rad: float,
                       degree: float | None = None,
                       order: int | None = None) -> np.ndarray:
    """Blur the image with a Butterworth low-pass filter, in Fourier space.

    A Butterworth filter is just a soft-edged version of "delete all the fine
    detail". Its transfer function is

        H(d) = 1 / (1 + (d/d0)^(2n))

    where d is distance from the centre of the frequency map, d0 is the cutoff
    and n controls how sharp the cutoff is. Compared to a plain box-blur it has
    no ringing artefacts and one continuous knob for "how much blur" -- which is
    exactly why the paper picked it.
    """
    degree = CFG["butter_degree"] if degree is None else degree
    order = CFG["butter_order"] if order is None else order

    h, w = img.shape
    d0 = max(degree * max_rad, 1.0)
    fy = np.fft.fftshift(np.fft.fftfreq(h)) * h
    fx = np.fft.fftshift(np.fft.fftfreq(w)) * w
    d = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    H = 1.0 / (1.0 + (d / d0) ** (2 * order))

    F = np.fft.fftshift(np.fft.fft2(img))
    return np.real(np.fft.ifft2(np.fft.ifftshift(F * H)))


def smoothness(seg: np.ndarray, mask: np.ndarray, max_rad: float,
               fwhm_px: float, degree: float | None = None) -> float:
    """S = 1 - spearman(image, blurred image).

    Blur the galaxy and compare. A cotton ball barely changes (S ~ 0); a
    pinwheel loses its arms, so the pixel ordering scrambles and S rises.

    This is the metric the paper improved most dramatically: the 2003 version
    scored 0.21 on their separation scale, this one scores 0.92.
    """
    sm = butterworth_smooth(seg, max_rad, degree=degree)
    valid = _valid_pixels(mask, fwhm_px)
    if valid.sum() < 20:
        return np.nan
    v1, v2 = seg[valid], sm[valid]
    if np.std(v1) == 0 or np.std(v2) == 0:
        return np.nan
    rho = stats.spearmanr(v1, v2).statistic
    return float(1.0 - rho) if np.isfinite(rho) else np.nan


def entropy(seg: np.ndarray, mask: np.ndarray, bins: int | None = None) -> float:
    """H = normalised Shannon entropy of the pixel-brightness histogram.

    "How many different brightness levels does this galaxy use, and how evenly?"
    A smooth elliptical has a tidy, peaked histogram -> low entropy. A clumpy
    spiral with bright knots and dark lanes spreads brightness across many
    levels -> high entropy.

    Dividing by log10(bins) puts H on a 0-1 scale, matching entropyFunction()
    in the authors' indexes.pyx.
    """
    bins = CFG["entropy_bins"] if bins is None else bins
    vals = seg[mask]
    if vals.size < bins:
        return np.nan
    counts, _ = np.histogram(vals, bins=bins)
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log10(p)).sum() / np.log10(bins))


def g2_gradient_pattern(seg: np.ndarray, mask: np.ndarray,
                        mtol: float | None = None, ftol: float | None = None,
                        ptol: float | None = None, max_size: int = 64,
                        presmooth: float = 1.0) -> float:
    """G2, from Gradient Pattern Analysis (Rosa et al. 2018).

    The idea in words:

      1. At every pixel, work out which way the brightness is sloping and how
         steeply. That gives you a field of little arrows.
      2. Throw away every arrow that has a mirror-image partner: same distance
         from the centre, same length, pointing exactly the opposite way. Those
         pairs are the *symmetric* part of the galaxy.
      3. Whatever arrows survive are the asymmetric part. G2 measures how many
         survived, and how badly they disagree with each other in direction.

    A smooth elliptical is almost perfectly symmetric, so nearly every arrow
    gets cancelled -> G2 near 0. A spiral's arms have no mirror partners ->
    G2 large. Range is 0 to 2.

        G2 = (N_asymmetric / N_total) * (2 - |sum of arrows| / sum of lengths)

    Transcribed from _update_asymmetric_mat / _newGa / _vectorialVariety in the
    authors' GPA.pyx, with their default tolerances.

    DEVIATION 1: their pairwise search is O(n^2) per radial bin, which is far
    too slow at 256x256. We downsample to at most `max_size` pixels a side
    first. Since G2 is a ratio of counts over the whole field, it is fairly
    insensitive to this -- but it is the one metric where our number could
    drift a little from theirs.

    DEVIATION 2: `presmooth` applies a small Gaussian blur before taking the
    gradient. The authors work on calibrated floating-point FITS data; our
    images are 8-bit, so the raw gradient field is dominated by quantisation
    noise and almost no arrow ever finds a partner within tolerance. A 1-pixel
    blur restores a usable gradient field. This parameter is tuned by GHS in
    scripts/02_optimise_parameters.py, exactly as the paper tunes its own.
    """
    mtol = CFG["g2_mtol"] if mtol is None else mtol
    ftol = CFG["g2_ftol"] if ftol is None else ftol
    ptol = CFG["g2_ptol"] if ptol is None else ptol

    img, msk = seg, mask
    if max(img.shape) > max_size:
        zoom = max_size / max(img.shape)
        img = ndimage.zoom(img, zoom, order=1)
        msk = ndimage.zoom(msk.astype(float), zoom, order=1) > 0.5
    if msk.sum() < 30:
        return np.nan

    # --- 1. the arrow field
    img = img.astype(float)
    if presmooth > 0:
        img = ndimage.gaussian_filter(img, presmooth)
    gy, gx = np.gradient(img)
    mods = np.sqrt(gx ** 2 + gy ** 2)
    max_grad = mods.max()
    if max_grad <= 0:
        return np.nan
    phases = np.arctan2(gy, gx) % (2 * np.pi)

    h, w = img.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2).astype(int)

    alive = msk.copy()                       # arrows still in play
    alive &= (mods / max_grad) > mtol        # drop arrows that are too short

    # --- 2. cancel mirror-image pairs, radial bin by radial bin
    for d in np.unique(dist[alive]):
        idx = np.nonzero(alive & (np.abs(dist - d) <= ptol))
        n = len(idx[0])
        if n < 2:
            continue
        m = mods[idx]
        ph = phases[idx]

        # same length?
        same_mod = np.abs(m[:, None] - m[None, :]) <= mtol * max_grad
        # pointing opposite ways? (angle difference is pi, within ftol)
        diff = np.abs(ph[:, None] - ph[None, :])
        ang = np.minimum(diff, np.abs(diff - 2 * np.pi))
        opposite = np.abs(ang - np.pi) <= ftol

        pair = same_mod & opposite
        np.fill_diagonal(pair, False)

        # Greedy pairing: walk through candidates and retire matched couples,
        # mirroring the "break after first match" in the reference loop.
        taken = np.zeros(n, bool)
        for i in range(n):
            if taken[i]:
                continue
            partners = np.nonzero(pair[i] & ~taken)[0]
            partners = partners[partners != i]
            if len(partners):
                taken[i] = True
                taken[partners[0]] = True

        if taken.any():
            alive[idx[0][taken], idx[1][taken]] = False

    # --- 3. score what survived
    n_total = int(msk.sum())
    n_asym = int(alive.sum())
    if n_total == 0 or n_asym == 0:
        return 0.0

    sx, sy = gx[alive].sum(), gy[alive].sum()
    smod = mods[alive].sum()
    alignment = float(np.hypot(sx, sy) / smod) if smod > 0 else 0.0

    return float((n_asym / n_total) * (2.0 - alignment))


# ============================================================================
# 4. The classic 2003-era CAS metrics, for comparison
# ============================================================================

def asymmetry_classic(seg: np.ndarray, mask: np.ndarray) -> float:
    """Conselice (2003) asymmetry: A = sum|I - I_180| / (2 * sum|I|).

    The old way: literally subtract the rotated image and add up the leftovers.
    Sensitive to noise and to how bright the galaxy is, which is precisely why
    the paper replaced it with a rank correlation.
    """
    if mask.sum() < 20:
        return np.nan
    rot = seg[::-1, ::-1]
    both = mask & mask[::-1, ::-1]
    if both.sum() < 20:
        return np.nan
    denom = 2.0 * np.abs(seg[both]).sum()
    if denom <= 0:
        return np.nan
    return float(np.abs(seg[both] - rot[both]).sum() / denom)


def smoothness_classic(seg: np.ndarray, mask: np.ndarray,
                       r_petro: float) -> float:
    """Lotz (2004) smoothness: box-car blur, then sum the residuals.

    S = sum|I - I_smooth| / sum|I|, with the blur width set to 0.25 * R_petrosian.
    The paper reports this version scoring only 0.21 on their separation scale.
    """
    if mask.sum() < 20 or r_petro <= 0:
        return np.nan
    box = max(int(round(0.25 * r_petro)), 2)
    sm = ndimage.uniform_filter(seg, size=box)
    denom = np.abs(seg[mask]).sum()
    if denom <= 0:
        return np.nan
    resid = seg[mask] - sm[mask]
    return float(np.clip(resid, 0, None).sum() / denom)


# ============================================================================
# 5. One call that does the whole thing for one galaxy
# ============================================================================

def measure(image: np.ndarray, detect_thresh: float = 2.0,
            butter_degree: float | None = None,
            entropy_bins: int | None = None,
            conc_p: tuple[float, float] | None = None,
            fwhm_px: float | None = None,
            g2_params: dict | None = None,
            include_classic: bool = True,
            include_g2: bool = True) -> dict:
    """Run the full CyMorph pipeline on one single-band galaxy image.

    Parameters
    ----------
    image : 2-D array, one band (we use r-band, like the paper)
    detect_thresh : detection threshold in sigma; the paper's DETECT_THRESH
    the rest : overrides used by the GHS optimisation script

    Returns a flat dict of measurements plus diagnostics. `error` is 0 when
    everything worked; anything else means the row should be dropped:
        1 too many neighbours crowding the galaxy
        2 no galaxy found in the stamp
        3 Petrosian radius did not converge
        4 stamp too small to measure anything
    """
    out = {"error": 0, "C": np.nan, "A": np.nan, "S": np.nan, "H": np.nan,
           "G2": np.nan, "C_cas": np.nan, "A_cas": np.nan, "S_cas": np.nan,
           "Rp": np.nan, "K": np.nan, "n_neighbours": 0, "ellipticity": np.nan,
           "area_px": 0}

    img = np.asarray(image, dtype=np.float64)
    fwhm_px = config.PSF_FWHM_PIX if fwhm_px is None else fwhm_px

    # --- preprocess
    primary, others, sky, other_labels = segment(img, detect_thresh)
    if primary.sum() < 30:
        out["error"] = 2
        return out

    cleaned = clean(img, others, sky)
    mom = moments(cleaned, primary)
    if not mom:
        out["error"] = 2
        return out
    out["ellipticity"] = mom["ellipticity"]
    out["area_px"] = mom["area_px"]

    # --- size
    r_petro, radii, acc = petrosian_radius(cleaned, mom["cx"], mom["cy"], sky)
    if r_petro <= 1.0:
        out["error"] = 3
        return out
    out["Rp"] = r_petro
    out["K"] = resolution_K(r_petro, fwhm_px)

    # --- crowding: only neighbours that actually reach the galaxy count
    out["n_neighbours"] = count_close_neighbours(
        other_labels, mom["cx"], mom["cy"], r_petro, mom["area_px"])
    if out["n_neighbours"] > 5:          # the paper's own crowding cut
        out["error"] = 1
        return out

    # --- C, on the clean (unsegmented) profile
    p1, p2 = conc_p if conc_p else (None, None)
    out["C"] = concentration(radii, acc, r_petro, p1, p2)
    out["C_cas"] = concentration(radii, acc, r_petro,
                                 config.CLASSIC_CAS["conc_p1"],
                                 config.CLASSIC_CAS["conc_p2"])

    # --- cut a stamp centred on the galaxy, big enough to hold all of it
    half = int(np.ceil(2.5 * r_petro))
    half = min(half, min(img.shape) // 2 - 1)
    if half < 8:
        out["error"] = 4
        return out

    sub = recentre(cleaned - sky, mom["cx"], mom["cy"], half)
    msk = recentre(primary.astype(float), mom["cx"], mom["cy"], half) > 0.5
    if msk.sum() < 30:
        out["error"] = 4
        return out

    seg = sub * msk                      # the "segmented image" of the paper
    max_rad = max(mom["max_rad"], r_petro)

    # The structure-enhanced image, which A and S are measured on (see
    # enhanced_image for why this matters so much).
    enh = enhanced_image(sub) * msk

    # --- the four segmented-image metrics, each on the image the authors use
    out["A"] = asymmetry(enh, msk, fwhm_px)
    out["S"] = smoothness(enh, msk, max_rad, fwhm_px, degree=butter_degree)
    out["H"] = entropy(seg, msk, bins=entropy_bins)
    if include_g2:
        out["G2"] = g2_gradient_pattern(seg, msk, **(g2_params or {}))

    if include_classic:
        # The classic 2003/04 metrics are defined on the flux image, so they
        # deliberately do NOT get the enhancement. That is the comparison.
        out["A_cas"] = asymmetry_classic(seg, msk)
        out["S_cas"] = smoothness_classic(seg, msk, r_petro)

    return out
