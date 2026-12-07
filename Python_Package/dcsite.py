"""Data center siting suitability scoring in plain Python (no ArcGIS needed).

The whole tool is this one file: scoring engine, file reading and writing, maps, hexagon grid
and command line. Keep it beside dc_weights.json and dc_factor_schema.csv.

Command line:  python dcsite.py <command> ...   (python dcsite.py <command> -h for options)
  python dcsite.py validate  units.gpkg
  python dcsite.py score     units.gpkg scored.gpkg --mode two_part --balance 0.5 --map scored.png
  python dcsite.py retrain   units.gpkg --presence HAS_DC -o my_weights.json
  python dcsite.py template  my_units.csv
  python dcsite.py hexgrid   boundary.gpkg grid.gpkg --size-km 25
  python dcsite.py weights

From Python (with this folder on the path):
  import dcsite
  units = dcsite.read_units("my_units.gpkg")
  scores, log = dcsite.score(units, mode="two_part", balance_market=0.5)

Needs numpy, pandas and openpyxl. Spatial files, maps and hexagon grids also need geopandas,
shapely, pyogrio and matplotlib.
"""

import argparse
import json
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd

__version__ = "1.0.0"

# ---- Scoring engine (numpy + pandas only) -------------------------------------------------------
# Modes:
#   model_any / model_large  The fitted US logistic regression (any / large facility).
#   two_part                 Market access (People factors) blended with site quality;
#                            the user sets the balance.
#   custom                   The user sets a weight for each factor group.
# Reference (model modes only):
#   study_area  Standardize factors within the input units (relative score, any country).
#   us          Standardize with US county means and SDs (US-calibrated probability).
# Direction basis:
#   observed    Use the sign each factor had in the US data.
#   planning    Risks and costs always lower the score (see PLANNING_DIRECTIONS).
# Missing data:
#   Factors the user does not supply are dropped and the weights rescaled. Blank values for
#   a single unit get the study-area median (or 0 for FILL_ZERO) and are counted in MISSING_N.
HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(HERE, "dc_weights.json")
SCHEMA_PATH = os.path.join(HERE, "dc_factor_schema.csv")

GROUPS = ["People", "Electricity", "Grid", "Water", "Land", "Climate", "Hazards", "Tax",
          "Connectivity"]
SITE_GROUPS = GROUPS[1:]
MODES = ("model_any", "model_large", "two_part", "custom")
# Output field per group. Names stay within 10 characters so they survive shapefile export.
GFIELD = dict(zip(GROUPS, ["G_PEOPLE", "G_ELEC", "G_GRID", "G_WATER", "G_LAND", "G_CLIMATE",
                           "G_HAZARD", "G_TAX", "G_CONNECT"]))

# Planning basis: these factors always raise (+1) or lower (-1) a site's score, whatever sign
# they had in the US data. Factors not listed keep their observed sign.
PLANNING_DIRECTIONS = dict.fromkeys(
    ["GRID_GEN_MW_50KM", "GRID_HV_PLANTS_50KM", "TAX_DC_INCENTIVE", "TAX_NO_SALES_TAX"], 1
) | dict.fromkeys(
    """ELEC_IND_PRICE_CKWH GRID_DIST_345KV_KM WATER_STRESS WATER_IAV WATER_SEV WATER_GW_DECLINE
    WATER_DROUGHT FLOOD_RIVERINE FLOOD_COASTAL LAND_AG_VALUE_ACRE LAND_RES_VALUE_ACRE
    CLIMATE_CDD_ANNUAL HAZF_EARTHQUAKE HAZF_HURRICANE HAZF_TORNADO HAZF_WILDFIRE HAZF_HAIL
    HAZF_ICE_STORM HAZF_HEAT_WAVE HAZF_STRONG_WIND HAZF_LIGHTNING CONN_IX_DIST_KM
    CONN_MAJOR_IX_DIST_KM""".split(),
    -1,
)
# For these fields a blank means "none" or "does not occur" (no groundwater decline, no
# hurricanes, no incentive), so blanks are filled with 0 instead of the study-area median.
FILL_ZERO = {"WATER_GW_DECLINE", "FLOOD_COASTAL", "GRID_PROPOSED_MW_50KM", "GRID_HV_PLANTS_50KM",
             "TAX_DC_INCENTIVE", "TAX_NO_SALES_TAX"} | {
    f for f in PLANNING_DIRECTIONS if f.startswith("HAZF_")}

_SCHEMA = None  # cache for schema(); the CSV is read once per session


def schema():
    """Return the input field list (dc_factor_schema.csv) as a DataFrame.

    Columns include FIELD, GROUP, LABEL, UNITS, TRANSFORM and SUGGESTED_GLOBAL_SOURCE.
    """
    global _SCHEMA
    if _SCHEMA is None:
        _SCHEMA = pd.read_csv(SCHEMA_PATH)
    return _SCHEMA


def load_weights(path=None):
    """Load a weights file (default: the US weights beside this file) as a dict."""
    with open(path or WEIGHTS_PATH) as fh:
        return json.load(fh)


def _num(s):
    """Convert a column to numbers; anything that is not a number becomes NaN."""
    return pd.to_numeric(s, errors="coerce")


def _pctl(s):
    """Return the percentile rank (0-100) of each value within the study area, ties averaged."""
    return s.rank(pct=True, method="average") * 100.0


def _z(x, mean=None, sd=None):
    """Standardize a factor to z-scores.

    Uses the study area's own mean and SD unless US values are passed in. A factor that does
    not vary carries no information, so it returns all zeros instead of dividing by zero.
    """
    mean = x.mean() if mean is None else mean
    sd = x.std(ddof=0) if sd is None else sd
    if not sd or not np.isfinite(sd):
        return pd.Series(0.0, index=x.index)
    return (x - mean) / sd


def prepare(df, fields, W):
    """Transform the requested factor fields and fill blanks.

    Returns:
        A tuple (X, present, missing, n_missing): the transformed factors, the fields found,
        the fields not supplied, and how many blanks each unit had filled.
    """
    present = [f for f in fields if f in df.columns and _num(df[f]).notna().any()]
    X, n_missing = pd.DataFrame(index=df.index), pd.Series(0, index=df.index)
    for f in present:
        v = _num(df[f]).astype(float)
        v = v.fillna(0) if f in FILL_ZERO else v
        # Skewed money, distance and count factors are logged so a few extreme units do not
        # dominate; clipping keeps the log defined for zeros and negatives.
        how = W["transforms"].get(f, "none")
        if how == "log":
            v = np.log(v.clip(lower=1e-6))
        elif how == "log1p":
            v = np.log1p(v.clip(lower=0))
        n_missing += v.isna().astype(int)
        X[f] = v.fillna(v.median())
    return X, present, [f for f in fields if f not in present], n_missing


def _group_of():
    """Map each schema field to its factor group."""
    return schema().set_index("FIELD")["GROUP"]


def score_model(df, which, reference, W):
    """Score units with a fitted logistic regression (model_any or model_large).

    Returns:
        A tuple (out, log). out holds SCORE (probability), SCORE_PCTL, one G_* column per group
        (that group's contribution to the log-odds, which explains the score) and MISSING_N.
    """
    M = W["models"][which]
    fields = [f for f in M["factors"] if f != "LAND_RES_MISSING"]
    X, present, missing, nmiss = prepare(df, fields, W)
    # LAND_RES_MISSING is not an input field: it flags units with no residential land value.
    if "LAND_RES_MISSING" in M["factors"] and "LAND_RES_VALUE_ACRE" in df.columns:
        X["LAND_RES_MISSING"] = _num(df["LAND_RES_VALUE_ACRE"]).isna().astype(float)
        present.append("LAND_RES_MISSING")
    # Each factor's contribution to the log-odds: coefficient per SD times its z-score.
    contrib = {}
    for f in present:
        c = M["factors"][f]
        z = _z(X[f], c["us_mean"], c["us_sd"]) if reference == "us" else _z(X[f])
        contrib[f] = c["coef_per_sd"] * z
    out = pd.DataFrame(index=df.index)
    logit = sum(contrib.values(), pd.Series(M["intercept"], index=df.index, dtype=float))
    out["SCORE"] = 1 / (1 + np.exp(-logit))
    out["SCORE_PCTL"] = _pctl(out["SCORE"])
    group_of = _group_of()
    for g in GROUPS:
        cols = [f for f in contrib if group_of.get(f) == g]
        if cols:
            out[GFIELD[g]] = sum(contrib[c] for c in cols)
    out["MISSING_N"] = nmiss
    if reference == "us":
        note = "Probability calibrated to US county base rates."
    else:
        note = ("Factors standardized within this study area; SCORE is a relative likelihood, "
                "use SCORE_PCTL to compare units.")
    log = {"mode": which, "reference": reference, "factors_used": present,
           "factors_missing": missing, "note": note}
    return out, log


def _group_scores(df, groups, basis, W):
    """Score each factor group as a percentile.

    Within a group, each factor is standardized, given its direction (observed or planning)
    and weighted by its share of the group's coefficient size. The weighted sum is then
    ranked as a percentile across the study area.

    Returns:
        A tuple (gs, used, missing, nmiss): group percentiles, factors used per group,
        factors not supplied, and blanks filled per unit.
    """
    facs = {f: v for f, v in W["factors"].items() if v["group"] in groups}
    X, present, missing, nmiss = prepare(df, list(facs), W)

    def sign(f):
        if basis == "planning":
            return PLANNING_DIRECTIONS.get(f, facs[f]["direction"])
        return facs[f]["direction"]

    gs, used = {}, {}
    for g in groups:
        fs = [f for f in present if facs[f]["group"] == g]
        if fs:
            # Rescale the within-group weights over the factors actually supplied.
            wsum = sum(facs[f]["within_group_weight"] for f in fs)
            gs[g] = _pctl(
                sum((sign(f) * facs[f]["within_group_weight"] / wsum) * _z(X[f]) for f in fs)
            )
            used[g] = fs
    return gs, used, missing, nmiss


def _combine(group_pctl, weights):
    """Return the weighted mean of group percentiles and the weights actually used.

    Groups with no data are dropped and the remaining weights are rescaled to sum to 1.
    """
    avail = {g: w for g, w in weights.items() if g in group_pctl and w > 0}
    tot = sum(avail.values())
    if tot == 0:
        raise ValueError(
            "None of the weighted factor groups are present in the input. Add factor fields named "
            f"as in dc_factor_schema.csv (check with {VALIDATE_HINT})."
        )
    used = {g: w / tot for g, w in avail.items()}
    return sum(group_pctl[g] * w for g, w in used.items()), used


def default_custom_weights(W=None):
    """Return starting weights for custom mode.

    People gets the default market share; the other groups split the rest in proportion to
    the US site-quality weights.
    """
    W = W or load_weights()
    bm = W["default_balance_market"]
    return {"People": bm} | {g: round((1 - bm) * w, 4) for g, w in W["site_group_weights"].items()}


def score(df, mode="two_part", reference="study_area", balance_market=None,
          direction_basis="planning", group_weights=None, include_connectivity=False,
          weights_path=None):
    """Score every study unit for data center siting likelihood.

    Args:
        df: Input units, one row per unit, with factor fields named as in the schema.
        mode: "model_any", "model_large", "two_part" or "custom".
        reference: Model modes only: "study_area" (relative) or "us" (US-calibrated).
        balance_market: Two-part only: market access share, 0-1 (default from the weights).
        direction_basis: "planning" or "observed" (two-part and custom modes).
        group_weights: Custom only: {group: weight}; defaults to default_custom_weights().
        include_connectivity: Two-part only: add internet exchange distance to site quality.
        weights_path: Weights JSON to use instead of the US weights.

    Returns:
        A tuple (out, log): the fields to add to each unit (SCORE, SCORE_PCTL, SCORE_RANK,
        G_* group scores, MISSING_N) and a run log describing the settings and weights used.

    Raises:
        ValueError: For an unknown mode or group, a balance outside 0-1, or no usable factors.
    """
    W = load_weights(weights_path)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode.startswith("model_"):
        out, log = score_model(df, mode, reference, W)
    else:
        out = pd.DataFrame(index=df.index)
        log = {"mode": mode, "direction_basis": direction_basis}
        if mode == "two_part":
            bm = W["default_balance_market"] if balance_market is None else float(balance_market)
            if not 0 <= bm <= 1:
                raise ValueError("balance_market must be between 0 and 1")
            site_w = dict(W["site_group_weights"])
            # Connectivity is off by default: internet exchanges sit inside existing data
            # centers, so the factor partly measures past siting (reverse causation).
            if include_connectivity:
                site_w["Connectivity"] = max(site_w.get("Connectivity", 0), 0.10)
            gs, used, missing, nmiss = _group_scores(df, GROUPS, direction_basis, W)
            site, used_w = _combine({g: v for g, v in gs.items() if g in SITE_GROUPS}, site_w)
            market = gs.get("People")
            # With no People factors there is no market score, so score site quality only.
            bm_eff = bm if market is not None else 0.0
            out["MKT_PCTL"] = market if bm_eff > 0 else np.nan
            out["SITE_PCTL"] = _pctl(site)
            raw = bm_eff * (market if market is not None else 0.0) + (1 - bm_eff) * out["SITE_PCTL"]
            log |= {"balance_market": bm_eff, "site_group_weights_used": used_w}
            if bm_eff != bm:
                log["warning"] = "No People/market factors supplied: score is site quality only."
        else:
            gw = {g: float(w) for g, w in (group_weights or default_custom_weights(W)).items()
                  if w is not None and float(w) > 0}
            unknown = [g for g in gw if g not in GROUPS]
            if unknown:
                raise ValueError(f"Unknown group(s): {unknown}. Valid: {GROUPS}")
            gs, used, missing, nmiss = _group_scores(df, list(gw), direction_basis, W)
            raw, used_w = _combine(gs, gw)
            log |= {"group_weights_requested": gw, "group_weights_used": used_w,
                    "groups_dropped_no_data": sorted(set(gw) - set(used_w))}
        out["SCORE"] = raw / 100.0
        out["SCORE_PCTL"] = _pctl(raw)
        for g, v in gs.items():
            out[GFIELD[g]] = v
        out["MISSING_N"] = nmiss
        log |= {"factors_used": used, "factors_missing": missing}
    out["SCORE_RANK"] = out["SCORE_PCTL"].rank(ascending=False, method="min").astype(int)
    log |= {"n_units": int(len(df)), "weights_file": weights_path or WEIGHTS_PATH,
            "weights_version": W.get("version")}
    return out, log


def validate(df, W=None):
    """Check the input against the schema before scoring.

    Returns:
        A tuple (report, groups): a DataFrame with one row per schema field and its STATUS
        (ok, check, empty or missing), NULL_PCT and NOTE; and the number of usable factors
        per group.
    """
    W = W or load_weights()
    rows = []
    for _, r in schema().iterrows():
        f = r["FIELD"]
        row = {"FIELD": f, "GROUP": r["GROUP"]}
        if f not in df.columns:
            rows.append(row | {"STATUS": "missing", "NULL_PCT": None, "NOTE": ""})
            continue
        v = _num(df[f])
        null_pct = round(100 * v.isna().mean(), 1)
        bad = int(df[f].notna().sum() - v.notna().sum())  # text in a number column
        # Each check is (problem found?, message); every problem found goes in NOTE.
        checks = [
            (bad > 0, f"{bad} non-numeric values"),
            (W["transforms"].get(f) == "log" and (v <= 0).any(),
             f"{int((v <= 0).sum())} values <= 0 (log transform; treated as ~0)"),
            (r["UNITS"] == "0-5 score" and ((v < 0) | (v > 5)).any(), "values outside 0-5"),
            (r["UNITS"] == "0/1" and not set(v.dropna().unique()) <= {0, 1}, "expected 0/1"),
            (20 <= null_pct < 100 and f not in FILL_ZERO,
             f"{null_pct}% missing (filled with study-area median)"),
            (v.nunique() <= 1, "constant (no variation in study area: contributes nothing)"),
        ]
        note = [msg for hit, msg in checks if hit]
        status = "empty" if null_pct == 100 else "check" if note else "ok"
        rows.append(row | {"STATUS": status, "NULL_PCT": null_pct, "NOTE": "; ".join(note)})
    rep = pd.DataFrame(rows)
    usable = rep["STATUS"].isin(["ok", "check"]).groupby(rep["GROUP"]).sum().astype(int)
    return rep, usable.to_dict()


def fit_weights(df, presence_field, out_path, l2=1.0, W=None, min_coef=0.05):
    """Refit the weights to the user's own region and write them to a weights file.

    Fits an L2-penalized logistic regression of presence_field on the supplied factors with
    Newton's method (numpy only, so it runs without scikit-learn). The output has the same
    structure as the US weights file, so every scoring mode can use it.

    Args:
        df: Input units with factor fields and a presence field.
        presence_field: 1/0 field marking units that have a data center.
        out_path: Where to write the new weights JSON.
        l2: Penalty strength; higher values shrink coefficients toward zero.
        W: Starting weights (default: the US weights).
        min_coef: Factors with |coefficient| below this (per SD) are treated as noise.

    Returns:
        A tuple (new_weights, info) with the factors used and the number of presence units.

    Raises:
        ValueError: If fewer than 10 units have a data center.
    """
    W = W or load_weights()
    y = _num(df[presence_field]).fillna(0).clip(0, 1).astype(float).values
    if y.sum() < 10:
        raise ValueError("Need at least 10 units with a data center to retrain reliably.")
    X, present, missing, _ = prepare(df, [f for f in W["transforms"] if f != "LAND_RES_MISSING"], W)
    present = [f for f in present if X[f].std(ddof=0) > 0]
    # Design matrix: an intercept column plus each standardized factor.
    A = np.column_stack([np.ones(len(X))] + [_z(X[f]).values for f in present])
    P = np.eye(A.shape[1]) * l2
    P[0, 0] = 0  # the intercept is not penalized
    beta = np.zeros(A.shape[1])
    # Newton's method: each step solves (Hessian + penalty) * step = gradient.
    for _ in range(100):
        p = 1 / (1 + np.exp(-(A @ beta)))
        step = np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + P, A.T @ (y - p) - P @ beta)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    coefs = dict(zip(present, beta[1:]))
    group_of = _group_of()
    # Direction and within-group weight (share of the group's total |coefficient|) per factor.
    fac = {
        f: {"group": group_of.get(f), "direction": 1 if c > 0 else -1, "abs_coef": abs(float(c))}
        for f, c in coefs.items()
        if group_of.get(f) not in (None, "Control") and abs(c) >= min_coef
    }
    for v in fac.values():
        total = sum(w["abs_coef"] for w in fac.values() if w["group"] == v["group"])
        v["within_group_weight"] = v["abs_coef"] / total
    # Site group weights: each group's share of the total |coefficient| across site groups.
    # Connectivity stays off by default (reverse-causation risk); include_connectivity adds it.
    cs = {g: sum(v["abs_coef"] for v in fac.values() if v["group"] == g) for g in SITE_GROUPS}
    cs["Connectivity"] = 0
    tot = sum(cs.values()) or 1
    new = json.loads(json.dumps(W)) | {
        "version": W.get("version", "1.0") + "-retrained",
        "factors": fac,
        "source": f"Retrained on user data ({len(df)} units, {int(y.sum())} with data centers)",
        "site_group_weights": {g: round(v / tot, 4) for g, v in cs.items()},
    }
    new["models"]["model_retrained"] = {
        "intercept": float(beta[0]),
        "factors": {
            f: {"coef_per_sd": float(c), "us_mean": float(X[f].mean()),
                "us_sd": float(X[f].std(ddof=0))}
            for f, c in coefs.items()
        },
    }
    with open(out_path, "w") as fh:
        json.dump(new, fh, indent=2)
    return new, {"factors_used": present, "factors_missing": missing, "n_presence": int(y.sum())}


# ---- Reading and writing study units ------------------------------------------------------------
# Spatial formats need geopandas. Schema fields are matched case-insensitively.
VALIDATE_HINT = "`python dcsite.py validate`"
SPATIAL = {".gpkg", ".shp", ".geojson", ".json", ".fgb", ".gdb"}
TABULAR = {".csv", ".xlsx"}


def _ext(path):
    """Return a path's lower-case extension (handles a trailing slash on .gdb folders)."""
    return os.path.splitext(path.rstrip("/\\"))[1].lower()


def read_units(path, layer=None):
    """Read study units from a spatial file or a table.

    Args:
        path: GeoPackage, shapefile, GeoJSON, FlatGeobuf, file geodatabase, CSV or Excel file.
        layer: Layer (spatial files) or sheet (Excel) to read; default is the first.

    Returns:
        A DataFrame (a GeoDataFrame for spatial input) with schema fields renamed to upper
        case, so "water_stress" matches WATER_STRESS.

    Raises:
        ValueError: For an unsupported file type.
    """
    ext = _ext(path)
    if ext in SPATIAL:
        import geopandas as gpd

        df = gpd.read_file(path, layer=layer) if layer else gpd.read_file(path)
        if ext == ".shp":
            warnings.warn(
                "Shapefiles cut field names to 10 characters, so most schema fields won't match. "
                "Use GeoPackage (.gpkg) or CSV instead."
            )
    elif ext == ".csv":
        df = pd.read_csv(path)
    elif ext == ".xlsx":
        df = pd.read_excel(path, sheet_name=layer or 0)
    else:
        raise ValueError(f"Unsupported file type '{ext}'. Use one of: {sorted(SPATIAL | TABULAR)}")
    fields = set(schema()["FIELD"])
    return df.rename(columns={c: c.upper() for c in df.columns if c.upper() in fields})


def write_units(df, path, layer=None):
    """Write scored units; the format follows the file extension.

    Spatial output (e.g. .gpkg) needs geometry; tables (.csv, .xlsx) drop it.

    Returns:
        The path written.

    Raises:
        ValueError: For an unsupported type, or spatial output from input without geometry.
    """
    ext = _ext(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    table = pd.DataFrame(df.drop(columns="geometry", errors="ignore"))
    if ext in SPATIAL:
        if not hasattr(df, "geometry"):
            raise ValueError("Output is spatial but the input has no geometry; use .csv instead.")
        df.to_file(path, **({"layer": layer or "scored"} if ext == ".gpkg" else {}))
    elif ext == ".csv":
        table.to_csv(path, index=False)
    elif ext == ".xlsx":
        table.to_excel(path, index=False)
    else:
        raise ValueError(f"Unsupported file type '{ext}'. Use one of: {sorted(SPATIAL | TABULAR)}")
    return path


def write_template(path, n_rows=0):
    """Write a blank input table with every schema field, plus the field guide.

    An Excel template gets the guide as a second sheet; a CSV template gets a second CSV
    named <name>_field_guide.csv.

    Returns:
        The path written.
    """
    s = schema()
    tmpl = pd.DataFrame(columns=["UNIT_ID", "UNIT_NAME"] + s["FIELD"].tolist(), index=range(n_rows))
    if _ext(path) == ".xlsx":
        with pd.ExcelWriter(path) as xw:
            tmpl.to_excel(xw, sheet_name="units", index=False)
            s.to_excel(xw, sheet_name="field_guide", index=False)
    else:
        tmpl.to_csv(path, index=False)
        s.to_csv(os.path.splitext(path)[0] + "_field_guide.csv", index=False)
    return path


# ---- Quick-look PNG maps (matplotlib) -----------------------------------------------------------
def _plt():
    """Import matplotlib with a file-only backend, so maps work without a display."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def score_map(gdf, path, field="SCORE_PCTL", title=None, points=None, dpi=150):
    """Save a choropleth map of one score field, with the top 10 units outlined in red.

    Args:
        gdf: Scored units with geometry.
        path: PNG file to write.
        field: Field to map.
        title: Map title (a default is built from the field name).
        points: Optional GeoDataFrame of points (e.g. existing data centers) to overlay.
        dpi: Image resolution.

    Returns:
        The path written.
    """
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 7))
    gdf.plot(column=field, ax=ax, cmap="YlGnBu", legend=True, linewidth=0.1, edgecolor="#bbbbbb",
             legend_kwds={"shrink": 0.6, "label": field}, missing_kwds={"color": "#eeeeee"})
    if points is not None and len(points):
        points.to_crs(gdf.crs).plot(ax=ax, markersize=6, color="#d62728")
    if "SCORE_RANK" in gdf:
        gdf.nsmallest(10, "SCORE_RANK").boundary.plot(ax=ax, color="#d62728", linewidth=1.2)
    ax.set_title(title or f"Data center siting score ({field}); top 10 outlined in red")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def group_panel(gdf, path, dpi=120):
    """Save one small map per group score (G_* fields) to show why a place scores high.

    Returns:
        The path written, or None if the input has no G_* fields.
    """
    cols = [c for c in gdf.columns if c.startswith("G_")]
    if not cols:
        return None
    plt = _plt()
    nrow = -(-len(cols) // 3)  # ceiling division: three maps per row
    fig, axs = plt.subplots(nrow, 3, figsize=(15, 3.6 * nrow), squeeze=False)
    for ax in axs.flat:
        ax.set_axis_off()
    for ax, c in zip(axs.flat, cols):
        gdf.plot(column=c, ax=ax, cmap="YlGnBu", linewidth=0, legend=True,
                 legend_kwds={"shrink": 0.6})
        ax.set_title(c)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


# ---- Hexagon grid for study areas without suitable administrative units -------------------------
def hexgrid(boundary, size_km=25.0, clip=True):
    """Cover a boundary with flat-topped hexagons to use as study units.

    The grid is built in an equal-area projection centered on the boundary, so every cell has
    the same area. Attach factor values to the cells (e.g. with zonal statistics) before scoring.

    Args:
        boundary: GeoDataFrame of the study area (any CRS, but it must have one).
        size_km: Hexagon width, flat side to flat side, in km.
        clip: Clip edge cells to the boundary.

    Returns:
        A GeoDataFrame with UNIT_ID and AREA_SQKM, in the boundary's CRS.

    Raises:
        ValueError: If the boundary has no CRS.
    """
    import geopandas as gpd
    import shapely

    if boundary.crs is None:
        raise ValueError("Boundary has no CRS.")
    # Lambert azimuthal equal-area projection centered on the study area.
    c = boundary.to_crs(4326).union_all().centroid
    crs = f"+proj=laea +lat_0={c.y:.4f} +lon_0={c.x:.4f} +datum=WGS84 +units=m +no_defs"
    area = boundary.to_crs(crs).union_all()
    shapely.prepare(area)  # speeds up the many cell-boundary tests below
    w = size_km * 1000.0  # flat-to-flat width, m
    r = w / math.sqrt(3)  # center-to-corner radius, m
    angles = [math.radians(a) for a in range(0, 360, 60)]
    corners = [(r * math.cos(a), r * math.sin(a)) for a in angles]
    minx, miny, maxx, maxy = area.bounds
    # Columns of flat-topped hexagons sit 1.5 radii apart; every other column shifts half a cell.
    centers = [
        (x, y)
        for i, x in enumerate(np.arange(minx - r, maxx + 2 * r, 1.5 * r))
        for y in np.arange(miny - w + (w / 2 if i % 2 else 0), maxy + w, w)
    ]
    cells = shapely.polygons([[(x + dx, y + dy) for dx, dy in corners] for x, y in centers])
    cells = cells[shapely.intersects(cells, area)]
    if clip:  # only cells that cross the boundary need clipping
        edge = ~shapely.contains_properly(area, cells)
        cells[edge] = shapely.intersection(cells[edge], area)
    g = gpd.GeoDataFrame({"UNIT_ID": range(1, len(cells) + 1)}, geometry=cells, crs=crs)
    g = g[~g.geometry.is_empty & (g.geometry.area > 0)].reset_index(drop=True)
    g["AREA_SQKM"] = g.geometry.area / 1e6
    return g.to_crs(boundary.crs)


# ---- Command line -------------------------------------------------------------------------------
# Names accepted for --mode, mapped to the engine's mode codes.
MODE_ALIASES = {"any": "model_any", "large": "model_large", "model_any": "model_any",
                "model_large": "model_large", "two_part": "two_part", "two-part": "two_part",
                "custom": "custom"}


def _parse_group_weights(s):
    """Parse --group-weights text such as 'Grid=0.4,water=0.3' into {'Grid': 0.4, 'Water': 0.3}.

    Group names are case-insensitive. Returns None when no weights were given.
    """
    if not s:
        return None
    out = {}
    for part in s.split(","):
        k, _, v = part.partition("=")
        match = [g for g in GROUPS if g.lower() == k.strip().lower()]
        if not match:
            raise SystemExit(f"Unknown group '{k.strip()}'. Valid: {', '.join(GROUPS)}")
        out[match[0]] = float(v)
    return out


def cmd_validate(a):
    """Run `validate`: print each schema field's status; exit code 1 if no site factors."""
    df = read_units(a.input, a.layer)
    rep, groups = validate(df)
    print(f"{len(df)} units read from {a.input}\n")
    width = max(rep.FIELD.str.len())
    for _, r in rep.iterrows():
        print(f"  [{r.STATUS:7s}] {r.GROUP:12s} {r.FIELD:{width}s} {r.NOTE or ''}")
    print("\nFactors available per group: " + ", ".join(f"{g}={n}" for g, n in groups.items()))
    if a.report:
        rep.to_csv(a.report, index=False)
        print(f"Report written: {a.report}")
    if sum(n for g, n in groups.items() if g not in ("People", "Control")) == 0:
        msg = "no site factors found. Check field names against `python dcsite.py template`."
        print(f"ERROR: {msg}", file=sys.stderr)
        return 1
    return 0


def cmd_score(a):
    """Run `score`: score the units, write them with a run log, and print the top units."""
    df = read_units(a.input, a.layer)
    out, log = score(df, mode=MODE_ALIASES[a.mode], reference=a.reference, balance_market=a.balance,
                     direction_basis=a.basis, group_weights=_parse_group_weights(a.group_weights),
                     include_connectivity=a.include_connectivity, weights_path=a.weights)
    res = df.copy()
    for c in out.columns:
        res[c] = out[c].values
    write_units(res, a.output, a.out_layer)
    # The run log records every setting, so any map can be traced back to how it was made.
    log.update({"input": a.input, "output": a.output, "parameters": vars(a) | {"func": None}})
    log_path = os.path.splitext(a.output)[0] + "_runlog.json"
    with open(log_path, "w") as fh:
        json.dump(log, fh, indent=2, default=str)
    if log.get("factors_missing"):
        n_missing = len(log["factors_missing"])
        print(f"Note: {n_missing} schema factors not supplied (weights renormalized).")
    used = log.get("site_group_weights_used") or log.get("group_weights_used")
    if used:
        print("Group weights used: " + ", ".join(f"{g} {w:.2f}" for g, w in used.items()))
    if log.get("warning"):
        print("Warning: " + log["warning"])
    name = next((c for c in ("UNIT_NAME", "NAME", "COUNTY_NAME", "name") if c in res.columns), None)
    top = res.sort_values("SCORE_RANK").head(a.top)
    show = [c for c in [name, "SCORE_PCTL", "MKT_PCTL", "SITE_PCTL"] if c and c in top]
    print(f"\nTop {a.top} units:")
    print(top[show].round(1).to_string(index=False))
    if a.map:
        if hasattr(res, "geometry"):
            print(f"Map written: {score_map(res, a.map)}")
        else:
            print("Map skipped: input has no geometry.")
    print(f"\nScored units written: {a.output}\nRun log: {log_path}")
    return 0


def cmd_retrain(a):
    """Run `retrain`: fit weights to the user's region and write a weights file."""
    df = read_units(a.input, a.layer)
    if a.presence not in df.columns:
        raise SystemExit(f"Field '{a.presence}' not found.")
    new, info = fit_weights(df, a.presence, a.output, l2=a.l2)
    print(f"Fitted on {len(df)} units, {info['n_presence']} with a data center, "
          f"{len(info['factors_used'])} factors.")
    print("Site group weights: "
          + ", ".join(f"{g} {w:.2f}" for g, w in new["site_group_weights"].items()))
    print(f"Weights written: {a.output}  (use with: dcsite score ... --weights {a.output})")
    return 0


def cmd_template(a):
    """Run `template`: write a blank input table and field guide."""
    print(f"Template written: {write_template(a.output, a.rows)}")
    return 0


def cmd_hexgrid(a):
    """Run `hexgrid`: cover a boundary file with hexagons and save them."""
    import geopandas as gpd

    g = hexgrid(gpd.read_file(a.boundary), a.size_km)
    write_units(g, a.output, "hexgrid")
    print(f"{len(g)} hexagons ({a.size_km} km) written to {a.output}")
    return 0


def cmd_weights(a):
    """Run `weights`: print the site group weights and the default custom weights."""
    W = load_weights(a.weights)
    for title, w in (("Site group weights (two-part / custom):", W["site_group_weights"]),
                     ("\nDefault custom weights (market share 0.5):", default_custom_weights(W))):
        print(title)
        for g, v in w.items():
            print(f"  {g:12s} {v:.3f}")
    return 0


def build_parser():
    """Build the argument parser with one subcommand per cmd_* function."""
    p = argparse.ArgumentParser(
        prog="dcsite.py", description="Data center siting suitability scoring (no ArcGIS needed)."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="check input fields against the schema")
    v.add_argument("input")
    v.add_argument("--layer")
    v.add_argument("--report", help="write report CSV")
    v.set_defaults(func=cmd_validate)

    s = sub.add_parser("score", help="score study units")
    s.add_argument("input")
    s.add_argument("output")
    s.add_argument("--layer")
    s.add_argument("--out-layer")
    s.add_argument("--mode", default="two_part", choices=sorted(MODE_ALIASES),
                   help="weighting mode (default two_part)")
    s.add_argument("--balance", type=float, help="two_part: market access share 0-1 (default 0.5)")
    s.add_argument("--basis", default="planning", choices=["planning", "observed"],
                   help="direction basis (default planning)")
    s.add_argument("--reference", default="study_area", choices=["study_area", "us"],
                   help="model modes only")
    s.add_argument("--group-weights",
                   help="custom mode, e.g. 'People=0.4,Grid=0.3,Water=0.2,Hazards=0.1'")
    s.add_argument("--include-connectivity", action="store_true",
                   help="two_part: add IXP distance to site score")
    s.add_argument("--weights", help="weights JSON from `dcsite retrain` (default: US analysis)")
    s.add_argument("--map", help="also write a PNG map (spatial input only)")
    s.add_argument("--top", type=int, default=10, help="print the top N units")
    s.set_defaults(func=cmd_score)

    r = sub.add_parser("retrain", help="fit weights to your own region")
    r.add_argument("input")
    r.add_argument("--presence", required=True, help="1/0 field: unit has a data center")
    r.add_argument("-o", "--output", required=True)
    r.add_argument("--layer")
    r.add_argument("--l2", type=float, default=1.0, help="regularization strength (default 1.0)")
    r.set_defaults(func=cmd_retrain)

    t = sub.add_parser("template", help="write a blank input template (.csv or .xlsx)")
    t.add_argument("output")
    t.add_argument("--rows", type=int, default=0)
    t.set_defaults(func=cmd_template)

    h = sub.add_parser("hexgrid", help="cover a boundary with hexagons to use as study units")
    h.add_argument("boundary")
    h.add_argument("output")
    h.add_argument("--size-km", type=float, default=25.0)
    h.set_defaults(func=cmd_hexgrid)

    w = sub.add_parser("weights", help="print default weights")
    w.add_argument("--weights")
    w.set_defaults(func=cmd_weights)
    return p


def main(argv=None):
    """Run the command line; return the exit code (expected input errors return 1)."""
    a = build_parser().parse_args(argv)
    try:
        return a.func(a) or 0
    except (ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
