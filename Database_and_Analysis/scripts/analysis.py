"""Model analysis for the data center siting project, every step in one file.

Usage (from Database_and_Analysis):
    python scripts/analysis.py [OUTPUT_DIR] [step ...]

Steps (default: all, in this order):
    model      Fit and cross-validate LR and GBM for DC_PRESENT and DC_LARGE_PRESENT.
    rank       Turn permutation importance and LR coefficients into factor and group rankings.
    dropgroup  Refit without each factor group and record the AUC lost.
    score      Out-of-fold county scores and Moran's I of the residuals.
    weights    Write dc_weights.json and dc_factor_schema.csv into the ArcGIS toolkit folder.

Scope: the contiguous US plus DC (3,108 counties).
Models: LR = logistic regression on standardized factors (L2, C=0.5), whose coefficients go to
the toolkit; GBM = gradient boosting (depth 3), to catch thresholds and interactions.
Validation: leave one census division out (9 folds), so every prediction comes from a model
that never saw that region. Random 5-fold results are reported for comparison.
Variants: full (all factors); main (without the reverse-causation factors in RC); main_regprice
(main, with price set to the national median in retail-choice states plus a flag).
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as pr_auc, roc_auc_score as roc_auc
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Database_and_Analysis
STEP_NAMES = ("model", "rank", "dropgroup", "score", "weights")
# The first argument is the output folder unless it is a step name.
ARGS = sys.argv[1:] if __name__ == "__main__" else []
OUT = ARGS[0] if ARGS and ARGS[0] not in STEP_NAMES else os.path.join(ROOT, "output")
TOOLKIT = os.path.join(os.path.dirname(ROOT), "ArcGIS_Toolkit")
RNG = 42  # fixed seed so every run gives the same folds, shuffles and models

# Reverse-causation factors: internet exchanges are housed in data centers, and some proposed
# generation is being built to serve them, so these partly measure past siting.
RC = ["CONN_IX_DIST_KM", "CONN_MAJOR_IX_DIST_KM", "GRID_PROPOSED_MW_50KM"]
TARGETS = {"DC_PRESENT": "any", "DC_LARGE_PRESENT": "large"}

# The model factors: field: (group, transform, label, units, description, source outside the US).
# Skewed money, distance and count factors are logged ("log1p" where zeros occur) so a few
# extreme counties do not dominate. Screening removed near-duplicates (Spearman >= 0.84): water
# depletion and 2030 water stress (0.95-0.99 with current stress) and the exchange count (0.84
# with exchange distance). Floods use Aqueduct (worldwide) rather than FEMA's US-only data.
FACTORS = {
    "ELEC_IND_PRICE_CKWH": ("Electricity", "log", "Industrial electricity price",
        "US cents per kWh (any currency works: scoring is relative within your study area)",
        "Industrial electricity price", "National regulator / utility tariffs"),
    "GRID_GEN_MW_50KM": ("Grid", "log1p", "Generation capacity within 50 km", "MW",
        "Operating generation capacity within 50 km of the unit's interior point",
        "Global Power Plant Database (WRI), Global Energy Monitor"),
    "GRID_HV_PLANTS_50KM": ("Grid", "log1p", "High-voltage (>=230 kV) plants within 50 km", "count",
        "Power plants connected at >=230 kV within 50 km",
        "Global Energy Monitor; national grid operator"),
    "GRID_DIST_345KV_KM": ("Grid", "log1p", "Distance to 345 kV+ grid", "km",
        "Distance to nearest >=345 kV connection point (substation or plant)",
        "OpenStreetMap power=substation/line, Gridfinder"),
    "GRID_PROPOSED_MW_50KM": ("Grid", "log1p", "Proposed generation within 50 km", "MW",
        "Planned/proposed generation within 50 km", "Global Energy Monitor trackers"),
    "WATER_STRESS": ("Water", None, "Water stress", "0-5 score", "Aqueduct baseline water stress",
        "WRI Aqueduct 4.0 (global)"),
    "WATER_IAV": ("Water", None, "Year-to-year water supply variability", "0-5 score",
        "Aqueduct interannual variability", "WRI Aqueduct 4.0 (global)"),
    "WATER_SEV": ("Water", None, "Seasonal water supply variability", "0-5 score",
        "Aqueduct seasonal variability", "WRI Aqueduct 4.0 (global)"),
    "WATER_GW_DECLINE": ("Water", None, "Groundwater decline", "0-5 score",
        "Aqueduct groundwater table decline (0 if none)", "WRI Aqueduct 4.0 (global)"),
    "WATER_DROUGHT": ("Water", None, "Drought risk", "0-5 score", "Aqueduct drought risk",
        "WRI Aqueduct 4.0 (global)"),
    "FLOOD_RIVERINE": ("Hazards", None, "Riverine flood risk", "0-5 score",
        "Aqueduct riverine flood risk", "WRI Aqueduct 4.0 (global)"),
    "FLOOD_COASTAL": ("Hazards", None, "Coastal flood risk", "0-5 score",
        "Aqueduct coastal flood risk", "WRI Aqueduct 4.0 (global)"),
    "LAND_AG_VALUE_ACRE": ("Land", "log", "Farmland value per acre", "currency per area",
        "Farmland value per unit area", "National agricultural census / land registry"),
    "LAND_FARM_SHARE_PCT": ("Land", None, "Share of land in farms", "%",
        "Share of unit area in agriculture", "ESA WorldCover cropland share"),
    "LAND_RES_VALUE_ACRE": ("Land", "log", "Residential land value per acre", "currency per area",
        "Residential land value per unit area", "Land registry / property statistics"),
    "CLIMATE_CDD_ANNUAL": ("Climate", None, "Cooling degree days", "degree-days (base 65F / 18.3C)",
        "Annual cooling degree days", "ERA5 / national met service"),
    "HAZF_EARTHQUAKE": ("Hazards", "log1p", "Earthquake frequency", "events/yr",
        "Annualized earthquake frequency", "GEM, USGS; ThinkHazard"),
    "HAZF_HURRICANE": ("Hazards", "log1p", "Hurricane frequency", "events/yr",
        "Annualized tropical cyclone frequency", "IBTrACS; ThinkHazard"),
    "HAZF_TORNADO": ("Hazards", "log1p", "Tornado frequency", "events/yr",
        "Annualized tornado frequency", "National met service"),
    "HAZF_WILDFIRE": ("Hazards", "log1p", "Wildfire frequency", "annual probability",
        "Annual burn probability", "GWIS / FIRMS"),
    "HAZF_HAIL": ("Hazards", "log1p", "Hail frequency", "events/yr", "Annualized hail frequency",
        "National met service"),
    "HAZF_ICE_STORM": ("Hazards", "log1p", "Ice storm frequency", "events/yr",
        "Annualized ice storm frequency", "National met service"),
    "HAZF_HEAT_WAVE": ("Hazards", "log1p", "Heat wave frequency", "events/yr",
        "Annualized heat wave frequency", "ERA5-derived"),
    "HAZF_STRONG_WIND": ("Hazards", "log1p", "Strong wind frequency", "events/yr",
        "Annualized strong wind frequency", "ERA5-derived"),
    "HAZF_LIGHTNING": ("Hazards", "log1p", "Lightning frequency", "events/yr",
        "Annualized lightning frequency", "WWLLN / satellite lightning climatology"),
    "POP_DENSITY_SQKM": ("People", "log1p", "Population density", "people per km2",
        "Population density", "WorldPop / GHSL / census"),
    "POP_GROWTH_2020_23": ("People", None, "Population growth 2020-23", "% change",
        "Recent population growth (about 3 years)", "Census / WorldPop"),
    "RUCC_2023": ("People", None, "Rural-urban code (1 metro .. 9 rural)", "1-9 code",
        "US Rural-Urban Continuum Code (US only; optional elsewhere)", "USDA ERS (US only)"),
    "EDU_BACHELORS_PCT": ("People", None, "Adults with bachelor's degree", "%",
        "Adults with a bachelor's degree or higher", "Census / Barro-Lee / national statistics"),
    "UNEMP_RATE_2023": ("People", None, "Unemployment rate", "%", "Unemployment rate",
        "Labor force survey"),
    "MED_HH_INCOME_2022": ("People", "log", "Median household income", "currency",
        "Median household income", "Census / national statistics"),
    "POP_WITHIN_100KM": ("People", "log", "Population within 100 km", "people",
        "Population living within 100 km", "WorldPop / GHSL"),
    "TAX_DC_INCENTIVE": ("Tax", None, "State data center tax incentive", "0/1",
        "Region offers a data center tax incentive", "National/regional tax code"),
    "TAX_NO_SALES_TAX": ("Tax", None, "State has no sales tax", "0/1",
        "No sales/VAT on equipment (or exempt)", "Tax code"),
    "CONN_IX_DIST_KM": ("Connectivity", "log1p", "Distance to internet exchange", "km",
        "Distance to nearest internet exchange point", "PeeringDB (global)"),
    "CONN_MAJOR_IX_DIST_KM": ("Connectivity", "log1p", "Distance to major internet exchange", "km",
        "Distance to nearest exchange with >=50 networks", "PeeringDB (global)"),
    "AREA_SQKM": ("Control", "log", "County area (control)", "km2",
        "Area of the spatial unit (used only by the model modes)", "Computed from geometry"),
}
GROUP = {f: v[0] for f, v in FACTORS.items()}
TRANSFORM = {f: v[1] or "none" for f, v in FACTORS.items()}
# The two flags added during modeling are not input fields.
FLAGS = {"LAND_RES_MISSING": "Land", "ELEC_RETAIL_CHOICE": "Electricity"}
LABELS = {f: v[2] for f, v in FACTORS.items()} | {
    "LAND_RES_MISSING": "(residential land value missing)",
    "ELEC_RETAIL_CHOICE": "(retail-choice state flag)",
}

# The 9 census divisions are the spatial cross-validation folds.
DIVISIONS = {
    "New England": "CT ME MA NH RI VT",
    "Mid-Atlantic": "NJ NY PA",
    "East North Central": "IL IN MI OH WI",
    "West North Central": "IA KS MN MO NE ND SD",
    "South Atlantic": "DE DC FL GA MD NC SC VA WV",
    "East South Central": "AL KY MS TN",
    "West South Central": "AR LA OK TX",
    "Mountain": "AZ CO ID MT NV NM UT WY",
    "Pacific": "CA OR WA",
}
STATE2DIV = {s: d for d, ss in DIVISIONS.items() for s in ss.split()}


def transform(v, how):
    """Log-transform a factor if its rule says "log" or "log1p"; clipping keeps the log defined."""
    if how == "log":
        return np.log(v.clip(lower=1e-6))
    return np.log1p(v.clip(lower=0)) if how == "log1p" else v


def group_of(col):
    """Return the factor group of a model column, including the two derived flags."""
    return FLAGS.get(col) or GROUP[col]


def groups_in(cols):
    """Map each factor group to its columns among cols."""
    grp = {}
    for c in cols:
        grp.setdefault(group_of(c), []).append(c)
    return grp


def load(target="DC_PRESENT"):
    """Load the modeling table for one target.

    Blanks: groundwater decline becomes 0 (no measured decline); residential land value gets
    the state median plus a LAND_RES_MISSING flag, because it is missing mostly in the rural
    Plains (not at random); any other blank gets the state median, then the national median.

    Returns:
        A tuple (m, X, y): the county table, the transformed factors and the 0/1 target.
    """
    m = pd.read_csv(f"{OUT}/county_master.csv", dtype={"FIPS": str})
    m = m[m["CONUS"]].reset_index(drop=True)
    m["DIVISION"] = m["STATE_ABBR"].map(STATE2DIV)
    m["WATER_GW_DECLINE"] = m["WATER_GW_DECLINE"].fillna(0)
    m["LAND_RES_MISSING"] = m["LAND_RES_VALUE_ACRE"].isna().astype(int)
    for c in FACTORS:
        m[c] = m[c].fillna(m.groupby("STATE_ABBR")[c].transform("median")).fillna(m[c].median())
    X = pd.DataFrame({c: transform(m[c].astype(float), v[1]) for c, v in FACTORS.items()})
    X["LAND_RES_MISSING"] = m["LAND_RES_MISSING"]
    return m, X, m[target].astype(int)


def models():
    """Return fresh, unfitted copies of the LR and GBM classifiers."""
    return {
        "LR": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=5000)),
        "GBM": HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
            min_samples_leaf=30, random_state=RNG,
        ),
    }


def spatial_oof(mname, X, y, divs):
    """Return out-of-fold probabilities: each division is predicted by a model that never saw it."""
    oof = np.zeros(len(y))
    for tr, te in LeaveOneGroupOut().split(X, y, divs):
        oof[te] = models()[mname].fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1]
    return oof


# ---- Step: model --------------------------------------------------------------------------------
def perm_drop(model, X, y, sets, base_auc, rng, reps=5):
    """Return the mean AUC loss when each set of columns is shuffled together.

    Shuffling breaks a factor's link to the outcome; the bigger the AUC drop on held-out
    counties, the more the model relies on that factor (permutation importance). All shuffled
    copies are scored in one predict call, which is much faster than one call per copy.
    """
    Xv, n = X.to_numpy(), len(X)
    shuffled = []
    for cols in sets.values():
        idx = [X.columns.get_loc(c) for c in cols]
        for _ in range(reps):
            Xp = Xv.copy()
            Xp[:, idx] = Xv[rng.permutation(n)][:, idx]
            shuffled.append(Xp)
    p = model.predict_proba(pd.DataFrame(np.vstack(shuffled), columns=X.columns))[:, 1]
    p = p.reshape(len(sets), reps, n)
    return {k: float(np.mean([base_auc - roc_auc(y, q) for q in ps])) for k, ps in zip(sets, p)}


def variant(name, m, X0):
    """Return the factor table for a model variant: full, main or main_regprice."""
    X = X0.copy() if name == "full" else X0.drop(columns=RC)
    if name == "main_regprice":
        rc = m["ELEC_RETAIL_CHOICE_STATE"].astype(bool)
        X.loc[rc, "ELEC_IND_PRICE_CKWH"] = X.loc[~rc, "ELEC_IND_PRICE_CKWH"].median()
        X["ELEC_RETAIL_CHOICE"] = rc.astype(int)
    return X


def run_variant(vname, m, X0, y, tag):
    """Cross-validate both models for one variant and compute permutation importance.

    Returns:
        A tuple (metrics, perm, coef, oof): per-fold and pooled AUC rows, permutation
        importance rows, the LR coefficients fitted on all counties, and out-of-fold
        predictions.
    """
    X = variant(vname, m, X0)
    divs = m["DIVISION"].values
    sets = {"factor": {c: [c] for c in X.columns}, "group": groups_in(X.columns)}
    rng = np.random.default_rng(RNG)
    metrics, perm, oofs = [], [], {}
    key = {"target": tag, "variant": vname}

    def metric(mname, cv, fold, yt, p):
        """Record ROC-AUC and PR-AUC for one fold (or for all folds pooled)."""
        metrics.append(key | {"model": mname, "cv": cv, "fold": fold, "n_test": len(yt),
                              "pos_test": int(yt.sum()), "roc_auc": roc_auc(yt, p),
                              "pr_auc": pr_auc(yt, p)})

    for mname in models():
        oof = np.zeros(len(y))
        for tr, te in LeaveOneGroupOut().split(X, y, divs):
            mdl = models()[mname].fit(X.iloc[tr], y.iloc[tr])
            oof[te] = p = mdl.predict_proba(X.iloc[te])[:, 1]
            yt = y.iloc[te]
            if yt.sum() == 0:  # AUC is undefined for a division with no data center counties
                continue
            metric(mname, "spatial", divs[te][0], yt, p)
            for level, s in sets.items():
                drops = perm_drop(mdl, X.iloc[te], yt, s, metrics[-1]["roc_auc"], rng)
                perm += [key | {"model": mname, "level": level, "name": k, "fold": divs[te][0],
                                "weight": int(yt.sum()), "auc_drop": v}
                         for k, v in drops.items()]
        oofs[f"{tag}_{vname}_{mname}"] = oof
        metric(mname, "spatial", "POOLED", y, oof)
        # Random 5-fold CV, to show how much spatial clustering inflates accuracy.
        oof_r = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=RNG).split(X, y):
            oof_r[te] = models()[mname].fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1]
        metric(mname, "random5", "POOLED", y, oof_r)
    # LR fitted on all counties: these coefficients are the ones the toolkit uses.
    lr = models()["LR"].fit(X, y)
    sc, clf = lr.named_steps["standardscaler"], lr.named_steps["logisticregression"]
    coef = pd.DataFrame(
        key | {"factor": X.columns, "coef_per_sd": clf.coef_[0],
               "odds_ratio_per_sd": np.exp(clf.coef_[0]), "mean": sc.mean_, "sd": sc.scale_}
    )
    intercept = pd.DataFrame([key | {"factor": "(intercept)", "coef_per_sd": clf.intercept_[0]}])
    return metrics, perm, pd.concat([coef, intercept]), pd.DataFrame(oofs, index=X.index)


def step_model():
    """Fit and cross-validate both models for both targets and save the results."""
    for target, tag in TARGETS.items():
        m, X0, y = load(target)
        res = [run_variant(v, m, X0, y, tag) for v in ("full", "main", "main_regprice")]
        met = pd.DataFrame([r for x in res for r in x[0]])
        met.to_csv(f"{OUT}/analysis_cv_metrics_{tag}.csv", index=False)
        perm = pd.DataFrame([r for x in res for r in x[1]])
        perm.to_csv(f"{OUT}/analysis_permutation_raw_{tag}.csv", index=False)
        coef = pd.concat([x[2] for x in res])
        coef.to_csv(f"{OUT}/analysis_lr_coefficients_{tag}.csv", index=False)
        oof = pd.concat([x[3] for x in res], axis=1)
        oof.insert(0, "FIPS", m["FIPS"])
        oof[target] = y
        oof.to_csv(f"{OUT}/analysis_oof_predictions_{tag}.csv", index=False)
        pooled = met[met.fold == "POOLED"].pivot_table(
            index=["variant", "model"], columns="cv", values=["roc_auc", "pr_auc"]
        )
        print(pooled.round(3).to_string())


# ---- Step: rank ---------------------------------------------------------------------------------
def read_both(name):
    """Read one analysis table for both targets (any and large) into one DataFrame."""
    return pd.concat([pd.read_csv(f"{OUT}/analysis_{name}_{t}.csv") for t in TARGETS.values()])


def step_rank():
    """Rank factors and factor groups by importance and save the rankings.

    Columns written:
        IMP_LR, IMP_GBM  Mean held-out AUC drop over the divisions, weighted by each
                         division's number of data center counties.
        WEIGHT           Mean of LR and GBM importance (negatives set to 0), scaled to sum to 1.
        STABILITY        Share of division x model runs where shuffling hurt AUC.
        DIRECTION        Sign of the LR coefficient (+ = more likely as the factor rises).
    """
    perm, coef = read_both("permutation_raw"), read_both("lr_coefficients")

    def table(level):
        """Build the importance table for "factor" or "group" level."""
        p = perm[perm.level == level]
        t = (
            p.groupby(["target", "variant", "model", "name"])
            .apply(lambda d: np.average(d["auc_drop"], weights=d["weight"]), include_groups=False)
            .unstack("model")
            .rename(columns={"LR": "IMP_LR", "GBM": "IMP_GBM"})
        )
        t["IMP_COMBINED"] = t[["IMP_LR", "IMP_GBM"]].clip(lower=0).mean(axis=1)
        pos = p.assign(pos=p.auc_drop > 0).groupby(["target", "variant", "name"])["pos"]
        t["STABILITY"] = pos.mean()
        t = t.reset_index()
        by = t.groupby(["target", "variant"])["IMP_COMBINED"]
        t["WEIGHT"] = by.transform(lambda s: s / s.sum())
        t["RANK"] = by.rank(ascending=False, method="min").astype(int)
        return t

    f = table("factor").rename(columns={"name": "factor"})
    f = f.merge(
        coef[["target", "variant", "factor", "coef_per_sd", "odds_ratio_per_sd"]],
        on=["target", "variant", "factor"], how="left",
    )
    f["DIRECTION"] = np.where(f["coef_per_sd"] > 0, "+", "-")
    f["LABEL"] = f["factor"].map(LABELS)
    f["GROUP"] = f["factor"].map(group_of)
    f["TRANSFORM"] = f["factor"].map(TRANSFORM).fillna("none")
    cols = ["target", "variant", "RANK", "factor", "LABEL", "GROUP", "WEIGHT", "DIRECTION",
            "odds_ratio_per_sd", "IMP_LR", "IMP_GBM", "STABILITY", "TRANSFORM"]
    f.sort_values(["target", "variant", "RANK"])[cols].to_csv(
        f"{OUT}/analysis_factor_ranking.csv", index=False
    )
    g = table("group").rename(columns={"name": "group"}).sort_values(["target", "variant", "RANK"])
    cols = ["target", "variant", "RANK", "group", "WEIGHT", "IMP_LR", "IMP_GBM", "STABILITY"]
    g[cols].to_csv(f"{OUT}/analysis_group_ranking.csv", index=False)
    w = g.pivot_table(index="group", columns=["target", "variant"], values="WEIGHT")
    print(w.round(3).sort_values(("large", "main"), ascending=False).to_string())


# ---- Step: dropgroup ----------------------------------------------------------------------------
def step_dropgroup():
    """Refit without each factor group and record the AUC lost (main variant, same CV).

    Permutation importance under-credits groups that overlap a dominant one; this asks how
    much would be lost if a whole group were unavailable.
    """
    rows = []
    for target, tag in TARGETS.items():
        m, X0, y = load(target)
        X0 = X0.drop(columns=RC)
        grp = groups_in(X0.columns)
        not_people = [c for c in X0.columns if group_of(c) not in ("People", "Control")]
        sets = (
            {"(all factors)": []}
            | {f"without {k}": v for k, v in grp.items() if k != "Control"}
            | {"People + Control only": not_people}
            | {"without People (siting factors only)": grp["People"]}
        )
        done = {}  # sets that drop the same columns share one fit
        for label, drop in sets.items():
            X = X0.drop(columns=drop)
            for mname in ("LR", "GBM"):
                k = (tuple(drop), mname)
                if k not in done:
                    oof = spatial_oof(mname, X, y, m["DIVISION"].values)
                    done[k] = (roc_auc(y, oof), pr_auc(y, oof))
                rows.append({"target": tag, "model": mname, "set": label, "n_factors": X.shape[1],
                             "roc_auc": done[k][0], "pr_auc": done[k][1]})
    d = pd.DataFrame(rows)
    full = d[d.set == "(all factors)"].set_index(["target", "model"])[["roc_auc", "pr_auc"]]
    d = d.merge(full.reset_index(), on=["target", "model"], how="left", suffixes=("", "_all"))
    d["roc_auc_loss"] = d["roc_auc_all"] - d["roc_auc"]
    d["pr_auc_loss"] = d["pr_auc_all"] - d["pr_auc"]
    d.to_csv(f"{OUT}/analysis_drop_group.csv", index=False)
    auc = d.pivot_table(index="set", columns=["target", "model"], values="roc_auc")
    print(auc.round(3).to_string())


# ---- Step: score --------------------------------------------------------------------------------
def morans_i(z, xy, k=8, perms=999, seed=0):
    """Return Moran's I of z and its permutation p-value (k nearest neighbors, perms shuffles).

    Positive I means similar values cluster in space; for model residuals, that points to a
    regional factor the model is missing.
    """
    # Each county's k nearest neighbors (the first neighbor is the county itself, so skip it).
    idx = NearestNeighbors(n_neighbors=k + 1).fit(xy).kneighbors(xy, return_distance=False)[:, 1:]
    z = z - z.mean()

    def stat(v):
        return len(v) / (len(v) * k) * np.sum(v[:, None] * v[idx]) / np.sum(v**2)

    obs = stat(z)
    rng = np.random.default_rng(seed)
    sims = np.array([stat(rng.permutation(z)) for _ in range(perms)])
    return obs, (np.sum(sims >= obs) + 1) / (perms + 1)


def step_score():
    """Score every county out of fold and test the residuals for spatial clustering.

    SCORE_* is the mean of the LR and GBM out-of-fold probabilities (main variant), so each
    county is scored by models that never saw its division. PCTL_* is the national percentile.
    """
    m = load()[0]
    cols = ["FIPS", "COUNTY_NAME", "STATE_ABBR", "DIVISION", "LAT", "LON", "DC_COUNT",
            "DC_PRESENT", "DC_LARGE_COUNT", "DC_LARGE_PRESENT"]
    s = m[cols].copy()
    oof = {t: pd.read_csv(f"{OUT}/analysis_oof_predictions_{t}.csv") for t in TARGETS.values()}
    for col, t, v in (("SCORE_ANY", "any", "main"), ("SCORE_LARGE", "large", "main"),
                      ("SCORE_LARGE_FULL", "large", "full")):
        s[col] = oof[t][[f"{t}_{v}_LR", f"{t}_{v}_GBM"]].mean(axis=1).values
    for c in ["SCORE_ANY", "SCORE_LARGE"]:
        s[c.replace("SCORE", "PCTL")] = (s[c].rank(pct=True) * 100).round(1)
    # Scale longitude by cos(38 deg), the middle US latitude, so distances are roughly equal.
    xy = np.radians(s[["LAT", "LON"]].values) * np.array([1, np.cos(np.radians(38))])
    mor = []
    for tgt, sc in (("DC_PRESENT", "SCORE_ANY"), ("DC_LARGE_PRESENT", "SCORE_LARGE")):
        i_y, p_y = morans_i(s[tgt].values.astype(float), xy)
        i_r, p_r = morans_i((s[tgt] - s[sc]).values, xy)
        mor.append({"target": tgt, "morans_I_outcome": i_y, "p_outcome": p_y,
                    "morans_I_residual": i_r, "p_residual": p_r})
    pd.DataFrame(mor).to_csv(f"{OUT}/analysis_morans_i.csv", index=False)
    s.drop(columns=["LAT", "LON"]).to_csv(f"{OUT}/analysis_county_scores.csv", index=False)
    print(pd.DataFrame(mor).round(3).to_string(index=False))
    cand = s[s.DC_LARGE_PRESENT == 0].nlargest(10, "SCORE_LARGE")
    names = cand["COUNTY_NAME"] + " " + cand["STATE_ABBR"]
    print("Top 10 without a large facility:", ", ".join(names))
    top50 = s.nlargest(50, "SCORE_LARGE")["DC_LARGE_PRESENT"].sum()
    chance = 50 * s.DC_LARGE_PRESENT.mean()
    print(f"Top 50 by SCORE_LARGE: {top50} have a large facility (chance: {chance:.1f})")


# ---- Step: weights ------------------------------------------------------------------------------
SITE_GROUPS = ["Electricity", "Grid", "Water", "Land", "Climate", "Hazards", "Tax", "Connectivity"]


def factor_weights(coefs, min_coef=0.05):
    """Return each factor's direction and within-group weight from LR coefficients.

    A factor's within-group weight is its share of its group's total |coefficient|. Factors
    in the Control group, or with |coefficient| below min_coef per SD, are left out as noise.
    """
    f = {
        k: {"group": GROUP.get(k), "direction": 1 if c > 0 else -1, "abs_coef": abs(float(c))}
        for k, c in coefs.items()
        if GROUP.get(k) not in (None, "Control") and abs(c) >= min_coef
    }
    for v in f.values():
        total = sum(w["abs_coef"] for w in f.values() if w["group"] == v["group"])
        v["within_group_weight"] = v["abs_coef"] / total
    return f


def step_weights(dest=TOOLKIT):
    """Write the toolkit's weights file and input schema.

    model_any / model_large  The main-variant LR formula: intercept, coefficient per SD, and
                             US mean and SD for each factor.
    two_part / custom        Each factor's direction and within-group weight, from the
                             large-facility LR, which holds People constant: a site factor's
                             coefficient is its effect at the same market size.
    Site group weights       Mean of each group's permutation-importance share and its
                             |coefficient| share. Connectivity is set to 0 (reverse causation).
    """
    coef, grank = read_both("lr_coefficients"), pd.read_csv(f"{OUT}/analysis_group_ranking.csv")

    def pick(target, variant):
        """Return the LR coefficient rows for one target and variant, indexed by factor."""
        return coef[(coef.target == target) & (coef.variant == variant)].set_index("factor")

    def model_block(target):
        """Return the weights-file entry for one fitted model (main variant)."""
        d = pick(target, "main")
        return {
            "intercept": float(d.loc["(intercept)", "coef_per_sd"]),
            "factors": {
                f: {"coef_per_sd": r.coef_per_sd, "us_mean": r["mean"], "us_sd": r["sd"]}
                for f, r in d.drop("(intercept)").iterrows()
            },
        }

    # Connectivity is not in the main model, so its coefficients come from the full model.
    large = pick("large", "main")["coef_per_sd"].drop(["(intercept)", "LAND_RES_MISSING"])
    conn = pick("large", "full")["coef_per_sd"].filter(like="CONN_")
    factors = factor_weights(pd.concat([large, conn]).to_dict())
    gw = grank[grank.target == "large"]
    perm = gw[gw.variant == "main"].set_index("group")["WEIGHT"]
    perm_s = pd.Series({g: perm.get(g, 0) for g in SITE_GROUPS}).clip(lower=0)
    coef_s = pd.Series(
        {g: sum(v["abs_coef"] for v in factors.values() if v["group"] == g) for g in SITE_GROUPS}
    )
    perm_s["Connectivity"] = coef_s["Connectivity"] = 0
    site_w = (perm_s / perm_s.sum() + coef_s / coef_s.sum()) / 2
    weights = {
        "version": "1.0",
        "source": "GEOG 392 data center siting project; US counties (CONUS), "
        "IM3 Data Center Atlas v2026.11.02",
        "models": {"model_any": model_block("any"), "model_large": model_block("large")},
        "transforms": TRANSFORM | {"LAND_RES_MISSING": "none"},
        "factors": {
            k: {kk: (round(vv, 6) if isinstance(vv, float) else vv) for kk, vv in v.items()}
            for k, v in factors.items()
        },
        "market_groups": ["People"],
        "site_group_weights": {g: round(float(w), 4) for g, w in site_w.items()},
        "default_balance_market": 0.5,
        "group_weights_large_model": {g: round(float(w), 4) for g, w in perm.items()},
    }
    with open(os.path.join(dest, "dc_weights.json"), "w") as fh:
        json.dump(weights, fh, indent=2)
    # The schema is the input field list users follow when preparing their own data.
    rows = []
    for f, (g, _, label, unit, desc, src) in FACTORS.items():
        v = factors.get(f)
        rows.append({
            "FIELD": f, "GROUP": g, "LABEL": label, "DESCRIPTION": desc, "UNITS": unit,
            "TRANSFORM": TRANSFORM[f],
            "DIRECTION": ("+" if v["direction"] > 0 else "-") if v else "n/a",
            "USED_IN_SITE_SCORE": bool(v) and g in SITE_GROUPS,
            "USED_IN_MARKET_SCORE": bool(v) and g == "People",
            "SUGGESTED_GLOBAL_SOURCE": src,
        })
    pd.DataFrame(rows).to_csv(os.path.join(dest, "dc_factor_schema.csv"), index=False)
    print(f"Weights and schema written to {dest}")
    print("site group weights:", weights["site_group_weights"])


STEPS = {"model": step_model, "rank": step_rank, "dropgroup": step_dropgroup,
         "score": step_score, "weights": step_weights}

if __name__ == "__main__":
    for name in [a for a in ARGS if a in STEPS] or list(STEPS):
        print(f"\n=== {name} ===", flush=True)
        STEPS[name]()
