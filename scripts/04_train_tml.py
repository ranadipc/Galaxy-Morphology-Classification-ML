"""
Pipeline A: train the traditional-ML classifiers on the CyMorph features.

This is the replication of the paper's Tables 3 and 4, plus the figures that
show it worked.

Produces:
  results/tables/ghs_comparison.csv    classic CAS vs CyMorph -- the paper's key claim
  results/tables/tml_2class.csv        our Table 3
  results/tables/tml_3class.csv        our Table 4, three-class row
  results/tables/tree_rules.txt        the Decision Tree's actual if-then rules
  results/figures/ghs_cymorph.png      our Fig. 4
  results/figures/ghs_classic.png      our Fig. 3
  results/figures/confusion_*.png
  results/figures/roc_2class.png       our Fig. 6
  results/figures/feature_pairplot.png

Run:  python -m scripts.04_train_tml
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config, dataset, ghs, models, plots

# The GHS values the paper reports, so our figures can be compared directly.
PAPER_GHS_CYMORPH = {"C": 0.84, "A": 0.83, "S": 0.92, "H": 0.87, "G2": 0.90}
PAPER_GHS_CLASSIC = {"C_cas": 0.79, "A_cas": 0.50, "S_cas": 0.21}

# The paper's own accuracy numbers, for the side-by-side table.
PAPER_OA_2CLASS = {"DecisionTree": 98.5, "SVM": 98.6, "MLP": 98.6, "CNN": 99.5}
PAPER_OA_3CLASS = {"DecisionTree": 78.7, "SVM": 78.5, "MLP": 78.8, "CNN": 82.7}


def load_features():
    path = config.DATA_PROC / "features.csv"
    if not path.exists():
        raise SystemExit("No features.csv -- run scripts/03_extract_features.py first.")
    df = pd.read_csv(path)
    good = df[df["error"] == 0].copy()
    print(f"loaded {len(df)} rows, {len(good)} with usable measurements "
          f"({100*len(good)/len(df):.1f}%)")
    return dataset.make_splits(good, label_col="y3")


def section(title):
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")


# ============================================================ 1. Do the features work?
def report_ghs(df):
    section("1. Do our features separate ellipticals from spirals?  (GHS)")

    cy = ghs.score_features(df, config.FEATURES_CYMORPH, "y2")
    cy["version"] = "CyMorph (ours)"
    cy["paper"] = cy["feature"].map(PAPER_GHS_CYMORPH)

    cas = ghs.score_features(df, config.FEATURES_CLASSIC, "y2")
    cas["version"] = "classic CAS (2003/04)"
    cas["paper"] = cas["feature"].map(PAPER_GHS_CLASSIC)

    both = pd.concat([cy, cas], ignore_index=True)
    both["delta_vs_paper"] = both["ghs"] - both["paper"]
    cols = ["version", "feature", "ghs", "paper", "delta_vs_paper",
            "auc_sep", "ks", "n_a", "n_b"]
    both = both[cols]
    both.to_csv(config.TABLES / "ghs_comparison.csv", index=False)

    print("\nGHS = how far apart the elliptical and spiral histograms sit.")
    print("0 = useless feature, 1 = perfect separation.\n")
    print(both.to_string(index=False, float_format=lambda v: f"{v:7.3f}"))

    print("\nThe paper's central claim is that CyMorph's C/A/S beat the classic")
    print("versions. Check that ordering holds for us:")
    for new, old in [("C", "C_cas"), ("A", "A_cas"), ("S", "S_cas")]:
        g_new = both.loc[both.feature == new, "ghs"]
        g_old = both.loc[both.feature == old, "ghs"]
        if len(g_new) and len(g_old):
            v_new, v_old = float(g_new.iloc[0]), float(g_old.iloc[0])
            verdict = "CONFIRMED" if v_new > v_old else "NOT confirmed"
            print(f"  {new}: {v_old:.3f} (classic) -> {v_new:.3f} (CyMorph)"
                  f"   {verdict}")

    plots.ghs_histograms(
        df, config.FEATURES_CYMORPH, "y2",
        "CyMorph metrics on DECaLS  (our version of Barchi et al. Fig. 4)",
        "ghs_cymorph.png", annotate_paper=PAPER_GHS_CYMORPH)
    plots.ghs_histograms(
        df, config.FEATURES_CLASSIC, "y2",
        "Classic CAS metrics on DECaLS  (our version of Barchi et al. Fig. 3)",
        "ghs_classic.png", annotate_paper=PAPER_GHS_CLASSIC)
    plots.feature_pairplot(df, config.FEATURES_CYMORPH, fname="feature_pairplot.png")

    corr = df[config.FEATURES_CYMORPH].corr()
    print("\nFeature correlations. The paper notes H and G2 carry overlapping")
    print("information -- check whether that shows up here:")
    print(corr.to_string(float_format=lambda v: f"{v:6.2f}"))
    corr.to_csv(config.TABLES / "feature_correlations.csv")

    return both


# ============================================================ 2. Train
def run_problem(df, label_col, class_names, feature_set, tag):
    """Train every model on one problem (2-class or 3-class) and report."""
    sub = df.dropna(subset=feature_set + [label_col])
    train = sub[sub["split"] == "train"]
    test = sub[sub["split"] == "test"]

    X_tr, y_tr = train[feature_set].to_numpy(), train[label_col].astype(int).to_numpy()
    X_te, y_te = test[feature_set].to_numpy(), test[label_col].astype(int).to_numpy()

    print(f"\nfeatures : {feature_set}")
    print(f"train    : {len(X_tr)}  ({np.bincount(y_tr)})")
    print(f"test     : {len(X_te)}  ({np.bincount(y_te)})")

    table, fitted = models.train_and_evaluate(X_tr, y_tr, X_te, y_te,
                                              class_names=class_names)

    show = table.drop(columns=[c for c in table.columns if c.startswith("F1_")])
    print("\n" + show.to_string(index=False,
                                float_format=lambda v: f"{v:7.4f}"))

    # The single most important line in this whole script.
    base = table.loc[table.model == "Baseline(majority)", "OA"]
    if len(base):
        b = float(base.iloc[0])
        best = table[table.model != "Baseline(majority)"]["OA"].max()
        print(f"\n  Always-guess-the-majority-class scores {100*b:.1f}%.")
        print(f"  Our best real model scores {100*best:.1f}%.")
        print(f"  So the models add {100*(best-b):.1f} percentage points of "
              f"genuine skill.")

    table.to_csv(config.TABLES / f"tml_{tag}.csv", index=False)

    cms = {r["model"]: r["confusion_matrix"] for _, r in
           pd.DataFrame([models.evaluate(
               y_te, m.predict(X_te),
               m.predict_proba(X_te) if hasattr(m, "predict_proba") else None,
               class_names) | {"model": n}
               for n, m in fitted.items()]).iterrows()}
    plots.confusion_matrices(
        cms, class_names,
        f"Traditional ML, {tag.replace('class', ' classes')} "
        f"-- rows are truth, columns are predictions",
        f"confusion_{tag}.png")

    return table, fitted, (X_te, y_te)


def main():
    df = load_features()
    report_ghs(df)

    # ------------------------------------------------------------ two classes
    section("2. Two classes: elliptical vs spiral  (the paper's Table 3)")
    t2, fitted2, (X_te2, y_te2) = run_problem(
        df, "y2", config.CLASS_NAMES_2, config.FEATURES_CYMORPH, "2class")

    print("\nSide by side with the paper (SDSS, K>=20, Overall Accuracy %):")
    print(f"  {'model':20s} {'ours':>8s} {'paper':>8s} {'diff':>8s}")
    for name, paper in PAPER_OA_2CLASS.items():
        row = t2[t2.model == name]
        if len(row):
            ours = 100 * float(row["OA"].iloc[0])
            print(f"  {name:20s} {ours:8.1f} {paper:8.1f} {ours-paper:+8.1f}")
        elif name == "CNN":
            print(f"  {name:20s} {'--':>8s} {paper:8.1f}   "
                  f"(see scripts/07_train_cnn.py)")

    curves = {}
    for name, model in fitted2.items():
        if name == "Baseline(majority)":
            continue
        r = models.roc_data(model, X_te2, y_te2)
        if r:
            curves[name] = r
    plots.roc_curves(curves, "Elliptical vs spiral on DECaLS "
                             "(our version of Barchi et al. Fig. 6a)",
                     "roc_2class.png")

    # The interpretable payoff: print the tree.
    rules = models.tree_rules(fitted2["DecisionTree"], config.FEATURES_CYMORPH,
                              max_depth=3)
    (config.TABLES / "tree_rules.txt").write_text(rules)
    print("\nThe Decision Tree's top three levels -- this is the whole model,")
    print("readable as arithmetic. A CNN cannot give you this:\n")
    print(rules[:1400])

    # ------------------------------------------------------------ three classes
    section("3. Three classes: E / S / SB  (the paper's Table 4)")
    t3, _, _ = run_problem(df, "y3", config.CLASS_NAMES_3,
                           config.FEATURES_CYMORPH, "3class")

    print("\nSide by side with the paper (SDSS, K>=20, Overall Accuracy %):")
    print(f"  {'model':20s} {'ours':>8s} {'paper':>8s} {'diff':>8s}")
    for name, paper in PAPER_OA_3CLASS.items():
        row = t3[t3.model == name]
        if len(row):
            ours = 100 * float(row["OA"].iloc[0])
            print(f"  {name:20s} {ours:8.1f} {paper:8.1f} {ours-paper:+8.1f}")

    # ------------------------------------------------------------ ablation
    section("4. Which features actually matter?  (not in the paper)")
    print("Drop one feature at a time and see what accuracy costs. This tells")
    print("us whether G2 -- much the hardest metric to implement -- earns its keep.\n")

    from sklearn.metrics import accuracy_score, balanced_accuracy_score

    rows = []
    for drop in [None] + config.FEATURES_CYMORPH:
        feats = [f for f in config.FEATURES_CYMORPH if f != drop]
        sub = df.dropna(subset=feats + ["y2"])
        tr, te = sub[sub.split == "train"], sub[sub.split == "test"]
        m = models.build_models()["RandomForest"]
        m.fit(tr[feats].to_numpy(), tr["y2"].astype(int))
        pred = m.predict(te[feats].to_numpy())
        rows.append({
            "dropped": drop or "(nothing)",
            "features": len(feats),
            "OA": accuracy_score(te["y2"].astype(int), pred),
            "balanced": balanced_accuracy_score(te["y2"].astype(int), pred),
            "n_test": len(te),
        })
    abl = pd.DataFrame(rows)
    full = abl.loc[abl.dropped == "(nothing)", "OA"].iloc[0]
    abl["cost"] = full - abl["OA"]
    abl.to_csv(config.TABLES / "feature_ablation.csv", index=False)
    print(abl.to_string(index=False, float_format=lambda v: f"{v:8.4f}"))
    print("\n'cost' = accuracy lost by removing that feature. Near zero means")
    print("the feature is redundant given the others.")

    print("\n\nAll tables -> results/tables/ ; all figures -> results/figures/")


if __name__ == "__main__":
    main()
