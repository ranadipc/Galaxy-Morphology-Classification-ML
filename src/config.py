"""
Project-wide settings: where things live, what the classes are, and the numeric
constants taken from the reference paper.

Everything that a human might want to change lives in this one file. If you find
yourself hard-coding a number anywhere else, it probably belongs here.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
MODELS = RESULTS / "models"

for _d in (DATA_RAW, DATA_PROC, RESULTS, FIGURES, TABLES, MODELS):
    _d.mkdir(parents=True, exist_ok=True)

GALAXY10 = DATA_RAW / "Galaxy10_DECals.h5"

RANDOM_SEED = 42

# ---------------------------------------------------------------- survey properties
# Galaxy10 DECaLS cutouts come from the DESI Legacy Imaging Surveys (DECaLS).
# Barchi et al. used SDSS DR7. Both numbers are kept so we can compare directly.
SURVEY = {
    "decals": {
        "pixel_scale": 0.262,   # arcsec / pixel
        "psf_fwhm": 1.30,       # arcsec, typical r-band seeing
    },
    "sdss": {
        "pixel_scale": 0.396,
        "psf_fwhm": 1.50,
    },
}
ACTIVE_SURVEY = "decals"

PIXEL_SCALE = SURVEY[ACTIVE_SURVEY]["pixel_scale"]
PSF_FWHM_ARCSEC = SURVEY[ACTIVE_SURVEY]["psf_fwhm"]
PSF_FWHM_PIX = PSF_FWHM_ARCSEC / PIXEL_SCALE     # ~4.96 px for DECaLS

# ---------------------------------------------------------------- classes
# The 10 native Galaxy10 DECaLS classes, straight from the astroNN docs.
GALAXY10_CLASSES = {
    0: "Disturbed",
    1: "Merging",
    2: "Round Smooth",
    3: "In-between Round Smooth",
    4: "Cigar Shaped Smooth",
    5: "Barred Spiral",
    6: "Unbarred Tight Spiral",
    7: "Unbarred Loose Spiral",
    8: "Edge-on without Bulge",
    9: "Edge-on with Bulge",
}

# How we fold those 10 into Barchi's scheme.
#   E  = elliptical / smooth      (Barchi's "early type")
#   S  = unbarred spiral          (Barchi's "late type", no bar)
#   SB = barred spiral
# Anything mapped to None is dropped from the analysis.
#
# `strict` is the defensible default:
#   - Disturbed / Merging have no counterpart in Barchi's scheme at all.
#   - Edge-on galaxies are spirals, but you physically cannot see whether they
#     have a bar, so including them would pollute the S / SB distinction.
#
# `with_edgeon` folds the edge-on classes into S. It gives ~50% more data at the
# cost of a muddier 3-class problem. This is a PROJECT DECISION, not a technical
# one -- switch it, rerun, and compare. See docs/03-what-we-built.md.
CLASS_MAPS = {
    "strict": {2: "E", 3: "E", 4: "E", 5: "SB", 6: "S", 7: "S"},
    "with_edgeon": {2: "E", 3: "E", 4: "E", 5: "SB", 6: "S", 7: "S", 8: "S", 9: "S"},
}
ACTIVE_CLASS_MAP = "strict"

# Integer codes, matching the paper's convention (0 = elliptical, 1 = spiral, 2 = barred).
CLASS_CODES_2 = {"E": 0, "S": 1, "SB": 1}     # two-class problem: SB counts as spiral
CLASS_CODES_3 = {"E": 0, "S": 1, "SB": 2}
CLASS_NAMES_2 = ["Elliptical", "Spiral"]
CLASS_NAMES_3 = ["Elliptical", "Spiral", "Barred Spiral"]

# ---------------------------------------------------------------- CyMorph parameters
# These are the DEFAULTS FROM THE AUTHORS' OWN CODE (github.com/paulobarchi/CyMorph),
# cross-checked against Table 2 and Section 3.2 of the paper. Do not change them
# casually -- the whole point of a replication is to use their numbers.
CYMORPH = {
    # Concentration: C = log10(R_p1 / R_p2), radii enclosing these fractions of
    # the flux inside 2*R_petrosian. Paper's optimised choice: 75% / 35%.
    "conc_p1": 0.75,
    "conc_p2": 0.35,
    "conc_density": 100,        # radial samples for the curve of growth

    # Smoothness: Butterworth low-pass, cutoff = smoothing_degree * galaxy_radius
    "butter_degree": 0.9,
    "butter_order": 3,

    # Entropy: number of histogram bins (their Entropy_KFolds)
    "entropy_bins": 150,

    # G2 (Gradient Pattern Analysis) tolerances
    "g2_mtol": 0.02,           # modulus tolerance   (their Ga_Tolerance)
    "g2_ftol": 0.04,           # phase tolerance     (their Ga_Angular_Tolerance)
    "g2_ptol": 1.0,            # radial-bin tolerance (their Ga_Position_Tolerance)

    # Pixels closer than this to the centre are excluded from A and S, because
    # the very core is dominated by the PSF rather than by real structure.
    "center_exclusion_fwhm": 0.2,
}

# Classic CAS definitions, for the "we beat the 2003 method" comparison.
# Conselice (2003) uses 80%/20% radii; Lotz (2004) uses 90%/50%.
CLASSIC_CAS = {
    "conc_p1": 0.8,
    "conc_p2": 0.2,
}

# ---------------------------------------------------------------- experiment setup
# Resolution cuts. Barchi used K >= 5, 10, 20 on SDSS. Our DECaLS galaxies are
# much better resolved, so these are recomputed from the data in script 02.
K_CUTS = [5, 10, 20]

SPLIT_FRACTIONS = (0.8, 0.1, 0.1)   # train / validation / test

FEATURES_CYMORPH = ["C", "A", "S", "H", "G2"]
FEATURES_CLASSIC = ["C_cas", "A_cas", "S_cas"]
