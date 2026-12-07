# -*- coding: utf-8 -*-
"""Data Center Siting Toolkit: an ArcGIS Pro Python toolbox in one self-contained file.

Keep this file beside dc_weights.json and dc_factor_schema.csv. Input: any polygon or point
layer whose fields follow dc_factor_schema.csv (counties, districts, a hex grid...). Use a file
geodatabase or GeoPackage: shapefiles cut field names to 10 characters. Needs only what ships
with ArcGIS Pro (arcpy, numpy, pandas). The scoring engine (the same code as dcsite.py in the
Python package) is in the first half of this file and the ArcGIS tools are in the second half.
"""

import datetime
import json
import os

import arcpy
import numpy as np
import pandas as pd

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


VALIDATE_HINT = "Validate Inputs"


# ---- ArcGIS tools -------------------------------------------------------------------------------
# Menu text shown in the tool dialogs, mapped to the engine's codes.
MODE_LABELS = {
    "Model weights - any data center": "model_any",
    "Model weights - large facility (>=250k sq ft)": "model_large",
    "Two-part - market access x site quality": "two_part",
    "Custom group weights": "custom",
}
REF_LABELS = {"Relative to study area": "study_area", "US-calibrated (US counties only)": "us"}
DIR_LABELS = {
    "Planning - risks and costs always lower the score": "planning",
    "Observed - directions found in US data": "observed",
}


def _param(label, name, datatype, required=False, direction="Input", value=None, choices=None):
    """Create a tool parameter, optionally with a default value and a drop-down list."""
    p = arcpy.Parameter(displayName=label, name=name, datatype=datatype, direction=direction,
                        parameterType="Required" if required else "Optional")
    if choices:
        p.filter.type, p.filter.list = "ValueList", list(choices)
    if value is not None:
        p.value = value
    return p


def _oid_field(table):
    """Return the name of a table's object ID field."""
    return arcpy.Describe(table).OIDFieldName


def _read_table(in_table, wanted):
    """Read the object ID and the wanted fields that exist into a DataFrame.

    Field names are matched case-insensitively and returned in schema spelling, so a layer
    with "water_stress" still supplies WATER_STRESS.
    """
    existing = {f.name.upper(): f.name for f in arcpy.ListFields(in_table)}
    pairs = [(w, existing[w.upper()]) for w in wanted if w.upper() in existing]
    cols = [_oid_field(in_table)] + [real for _, real in pairs]
    rows = list(arcpy.da.SearchCursor(in_table, cols))
    return pd.DataFrame(rows, columns=["__OID__"] + [w for w, _ in pairs])


def _write_fields(fc, oids, out):
    """Add the result fields to fc, replacing any old ones, and fill them by object ID."""
    ints = {"SCORE_RANK", "MISSING_N"}  # stored as LONG; every other result is DOUBLE
    existing = {f.name.upper() for f in arcpy.ListFields(fc)}
    for c in out.columns:
        if c.upper() in existing:
            arcpy.management.DeleteField(fc, c)
        arcpy.management.AddField(fc, c, "LONG" if c in ints else "DOUBLE")
    # arcpy needs plain Python numbers, with None for missing values.
    values = {
        oid: [None if pd.isna(v) else (int(v) if c in ints else float(v)) for c, v in zip(out, row)]
        for oid, row in zip(oids, out.itertuples(index=False))
    }
    with arcpy.da.UpdateCursor(fc, [_oid_field(fc)] + list(out.columns)) as cur:
        for row in cur:
            if row[0] in values:
                cur.updateRow([row[0]] + values[row[0]])


def _log_path(out_fc):
    """Return the run log path: <output>_runlog.json beside the geodatabase, not inside it."""
    ws = os.path.dirname(arcpy.Describe(out_fc).catalogPath)
    folder = os.path.dirname(ws) if ws.lower().endswith((".gdb", ".gpkg", ".sqlite")) else ws
    return os.path.join(folder, os.path.basename(out_fc) + "_runlog.json")


class Toolbox:
    """The toolbox ArcGIS Pro loads: lists the three tools in the order they are used."""

    def __init__(self):
        self.label = "Data Center Siting Toolkit"
        self.alias = "dcsite"
        self.tools = [ValidateInputs, ScoreSuitability, RetrainWeights]


class ValidateInputs:
    """Tool 1: report which schema factors the input supplies and flag problems."""

    def __init__(self):
        self.label = "1. Validate Inputs"
        self.description = ("Checks which siting factors in the input match the toolkit schema, "
                            "and flags missing, empty, out-of-range or constant fields.")
        self.canRunInBackground = False

    def getParameterInfo(self):
        """Parameters: [0] input units, [1] optional CSV report."""
        p_in = _param("Input study units (features or table)", "in_table",
                      ["GPFeatureLayer", "GPTableView"], True)
        p_out = _param("Report (CSV, optional)", "out_csv", "DEFile", direction="Output")
        p_out.filter.list = ["csv"]
        return [p_in, p_out]

    def execute(self, parameters, messages):
        """Validate the input and list each field's status in the tool messages."""
        df = _read_table(parameters[0].valueAsText, schema()["FIELD"].tolist())
        rep, groups = validate(df.drop(columns="__OID__"))
        arcpy.AddMessage(f"{len(df)} units read.")
        for _, r in rep.iterrows():
            note = f"  - {r.NOTE}" if r.NOTE else ""
            line = f"  [{r.STATUS:7s}] {r.GROUP:12s} {r.FIELD}{note}"
            (arcpy.AddWarning if r.STATUS in ("check", "empty") else arcpy.AddMessage)(line)
        arcpy.AddMessage("Factors available per group: "
                         + ", ".join(f"{g}={n}" for g, n in groups.items()))
        if groups.get("People", 0) == 0:
            arcpy.AddWarning("No People/market factors: two-part mode scores site quality only.")
        if sum(n for g, n in groups.items() if g not in ("People", "Control")) == 0:
            arcpy.AddError("No site factors found. Check field names against dc_factor_schema.csv.")
        if parameters[1].valueAsText:
            rep.to_csv(parameters[1].valueAsText, index=False)
            arcpy.AddMessage(f"Report written: {parameters[1].valueAsText}")


class ScoreSuitability:
    """Tool 2: score every study unit and write the results to a copy of the input."""

    def __init__(self):
        self.label = "2. Score Suitability"
        self.description = (
            "Scores every study unit for data center siting likelihood. Choose a weighting "
            "mode: the fitted US model, a two-part market x site score with an adjustable "
            "balance, or your own group weights. Writes SCORE, SCORE_PCTL, SCORE_RANK, "
            "per-group scores (G_*), MISSING_N, and a JSON run log."
        )
        self.canRunInBackground = False

    def getParameterInfo(self):
        """Parameters (the other methods refer to them by index): [0] input units, [1] output,
        [2] weighting mode, [3] market access share, [4] direction basis, [5] reference,
        [6] custom group weights, [7] include connectivity, [8] weights file."""
        p_bal = _param("Market access share (0 = site quality only, 1 = market only)",
                       "balance_market", "GPDouble", value=0.5)
        p_bal.filter.type, p_bal.filter.list = "Range", [0.0, 1.0]
        p_cw = _param("Custom group weights", "custom_weights", "GPValueTable")
        p_cw.columns = [["GPString", "Factor group"], ["GPDouble", "Weight"]]
        p_cw.filters[0].type, p_cw.filters[0].list = "ValueList", GROUPS
        p_cw.values = [[g, w] for g, w in default_custom_weights().items()]
        p_w = _param("Weights file (optional; default = US analysis)", "weights_file", "DEFile")
        p_w.filter.list = ["json"]
        return [
            _param("Input study units", "in_features", "GPFeatureLayer", True),
            _param("Output scored features", "out_features", "DEFeatureClass", True, "Output"),
            _param("Weighting mode", "mode", "GPString", True,
                   value="Two-part - market access x site quality", choices=MODE_LABELS),
            p_bal,
            _param("Direction basis", "direction_basis", "GPString",
                   value=list(DIR_LABELS)[0], choices=DIR_LABELS),
            _param("Reference (model modes)", "reference", "GPString",
                   value=list(REF_LABELS)[0], choices=REF_LABELS),
            p_cw,
            _param("Include connectivity in site score (reverse-causation risk)",
                   "include_connectivity", "GPBoolean", value=False),
            p_w,
        ]

    def updateParameters(self, parameters):
        """Enable only the settings that apply to the chosen mode."""
        mode = MODE_LABELS.get(parameters[2].valueAsText, "two_part")
        applies = {3: ["two_part"], 4: ["two_part", "custom"], 5: ["model_any", "model_large"],
                   6: ["custom"], 7: ["two_part"]}
        for i, modes in applies.items():
            parameters[i].enabled = mode in modes

    def updateMessages(self, parameters):
        """Warn about custom weights that do not sum to 1 and US calibration outside the US."""
        mode = MODE_LABELS.get(parameters[2].valueAsText, "two_part")
        if mode == "custom" and parameters[6].values:
            total = sum(float(w or 0) for _, w in parameters[6].values)
            if total <= 0:
                parameters[6].setErrorMessage("At least one group needs a weight above 0.")
            elif abs(total - 1) > 0.01:
                msg = f"Weights sum to {total:.2f}; they will be rescaled to 1."
                parameters[6].setWarningMessage(msg)
        if mode.startswith("model_") and REF_LABELS.get(parameters[5].valueAsText) == "us":
            msg = "US-calibrated probabilities are only meaningful for US counties."
            parameters[5].setWarningMessage(msg)

    def execute(self, parameters, messages):
        """Score the input, write the result fields to a copy, and save a JSON run log."""
        in_fc, out_fc, mode_label = (parameters[i].valueAsText for i in range(3))
        mode = MODE_LABELS[mode_label]
        custom = None
        if mode == "custom":
            custom = {g: float(w) for g, w in (parameters[6].values or [])}
        settings = {
            "mode": mode,
            "balance_market": parameters[3].value,
            "direction_basis": DIR_LABELS.get(parameters[4].valueAsText, "planning"),
            "reference": REF_LABELS.get(parameters[5].valueAsText, "study_area"),
            "group_weights": custom,
            "include_connectivity": bool(parameters[7].value),
        }
        arcpy.AddMessage(f"Mode: {mode_label}")
        df = _read_table(in_fc, schema()["FIELD"].tolist())
        if df.empty:
            arcpy.AddError("Input has no rows.")
            return
        weights_path = parameters[8].valueAsText
        out, log = score(df.drop(columns="__OID__"), weights_path=weights_path, **settings)

        # Write to a copy so the input layer is never modified. CopyFeatures keeps row order,
        # so results line up with the copy by position.
        arcpy.management.CopyFeatures(in_fc, out_fc)
        out_oids = [r[0] for r in arcpy.da.SearchCursor(out_fc, [_oid_field(out_fc)])]
        if len(out_oids) != len(df):
            arcpy.AddError("Row count changed during copy; cannot align results.")
            return
        _write_fields(out_fc, out_oids, out)

        # Record the settings as the user saw them in the dialog.
        settings |= {"mode": mode_label, "custom_weights": settings.pop("group_weights")}
        log.update({"input": in_fc, "output": out_fc, "parameters": settings,
                    "run_time": datetime.datetime.now().isoformat(timespec="seconds")})
        log_path = _log_path(out_fc)
        with open(log_path, "w") as fh:
            json.dump(log, fh, indent=2, default=str)

        if log.get("factors_missing"):
            arcpy.AddWarning(f"{len(log['factors_missing'])} schema factors not supplied "
                             f"(weights renormalized): {', '.join(log['factors_missing'])}")
        if log.get("groups_dropped_no_data"):
            arcpy.AddWarning("Groups with no data (weight redistributed): "
                             + ", ".join(log["groups_dropped_no_data"]))
        if log.get("warning"):
            arcpy.AddWarning(log["warning"])
        used = log.get("site_group_weights_used") or log.get("group_weights_used")
        if used:
            text = ", ".join(f"{g} {w:.2f}" for g, w in used.items())
            arcpy.AddMessage(f"Group weights used: {text}")
        arcpy.AddMessage(f"Fields written: {', '.join(out.columns)}")
        arcpy.AddMessage(f"Run log: {log_path}")


class RetrainWeights:
    """Tool 3 (optional): fit the weights to the user's own region."""

    def __init__(self):
        self.label = "3. Retrain Weights (optional)"
        self.description = (
            "Fits the factor weights to your own study area using a field that marks units "
            "with an existing data center (1/0). Writes a weights JSON that Score Suitability "
            "can use in any mode. Needs at least 10 units with a data center."
        )
        self.canRunInBackground = False

    def getParameterInfo(self):
        """Parameters: [0] input, [1] presence field, [2] output JSON, [3] penalty."""
        p_in = _param("Input study units", "in_features", "GPFeatureLayer", True)
        p_y = _param("Data center presence field (1 = has a data center)", "presence_field",
                     "Field", True)
        p_y.parameterDependencies = [p_in.name]
        p_y.filter.list = ["Short", "Long", "Double", "Float"]
        p_out = _param("Output weights file", "out_weights", "DEFile", True, "Output")
        p_out.filter.list = ["json"]
        p_l2 = _param("Regularization strength (higher = more conservative)", "l2", "GPDouble",
                      value=1.0)
        return [p_in, p_y, p_out, p_l2]

    def execute(self, parameters, messages):
        """Fit the weights and write the new weights file."""
        in_fc, yfield, out_json = (parameters[i].valueAsText for i in range(3))
        df = _read_table(in_fc, schema()["FIELD"].tolist() + [yfield])
        try:
            new, info = fit_weights(df.drop(columns="__OID__"), yfield, out_json,
                                    l2=float(parameters[3].value or 1.0))
        except ValueError as e:
            arcpy.AddError(str(e))
            return
        arcpy.AddMessage(f"Fitted on {len(df)} units, {info['n_presence']} with a data center, "
                         f"{len(info['factors_used'])} factors.")
        arcpy.AddMessage("Site group weights: "
                         + ", ".join(f"{g} {w:.2f}" for g, w in new["site_group_weights"].items()))
        arcpy.AddMessage(f"Weights file written: {out_json}. "
                         "Use it in Score Suitability -> 'Weights file'.")
