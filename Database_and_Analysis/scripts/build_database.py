"""Build the county database from the raw downloads, every step in one file.

Usage (from Database_and_Analysis):
    python scripts/build_database.py                    # every step, in order
    python scripts/build_database.py grid tax assemble  # selected steps only

Raw downloads are read from raw/ (paths in STEPS at the bottom) and results go to output/.
The counties step runs first because every other step joins to its county table. Each step
writes one table keyed on the 5-digit county FIPS code, kept as text so leading zeros survive.
To add a dataset, write one more function that saves output/factor_*.csv keyed on FIPS: the
assemble step joins every factor file automatically.
"""

import glob
import os
import re
import sys
import unicodedata

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Database_and_Analysis
EA = 5070  # CONUS Albers equal-area projection (meters), used for every area and distance


# ---- Shared helpers -----------------------------------------------------------------------------
def base(out, cols=None):
    """Read the county base table (optionally only some columns); FIPS stays text."""
    b = pd.read_csv(f"{out}/county_base.csv", dtype={"FIPS": str, "STATE_FIPS": str})
    return b[cols] if cols else b


def counties(out):
    """Read the county polygons in the equal-area projection."""
    return gpd.read_file(f"{out}/counties.gpkg", layer="counties").to_crs(EA)


def county_points(out):
    """Return one interior point per county, the origin of every distance factor.

    A representative point is always inside the county, unlike a centroid.
    """
    c = counties(out)
    return gpd.GeoDataFrame(c[["FIPS"]], geometry=c.representative_point(), crs=EA)


def to_points(df, lon, lat):
    """Turn a table with longitude and latitude columns into equal-area points."""
    return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df[lon], df[lat]), crs=4326).to_crs(EA)


def nearest_km(pts, targets):
    """Return the distance (km) from each county point to the nearest target, by FIPS."""
    d = gpd.sjoin_nearest(pts, targets[["geometry"]], how="left", distance_col="D")
    return d.groupby("FIPS")["D"].min() / 1000


def within_km(pts, targets, km):
    """Return one row per (county, target) pair with the target within km of the county."""
    buffers = pts.assign(geometry=pts.buffer(km * 1000))
    return gpd.sjoin(buffers, targets, predicate="contains", how="left")


# Connecticut: since 2022 the Census, FEMA and USDA report 9 planning regions (09110-09190)
# instead of the 8 legacy counties (09001-09015) in our boundary file. They don't nest, so a
# legacy county's missing value gets the mean of the regions, flagged in CT_FILLED.
CT_LEGACY = ["09001", "09003", "09005", "09007", "09009", "09011", "09013", "09015"]
CT_REGIONS = [f"091{i}0" for i in range(1, 10)]


def fill_ct(df, cols, key="FIPS"):
    """Return a copy of df with missing Connecticut legacy-county values set to the
    planning-region mean, and a CT_FILLED column marking the filled rows."""
    df = df.copy()
    means = df[df[key].isin(CT_REGIONS)][cols].mean(numeric_only=True)
    filled = pd.Series(False, index=df.index)
    for c in means.index:
        m = df[key].isin(CT_LEGACY) & df[c].isna()
        df.loc[m, c] = means[c]
        filled |= m
    df["CT_FILLED"] = filled
    return df


# ---- counties -----------------------------------------------------------------------------------
def build_counties(raw, out):
    """Build the county table every other dataset joins to.

    Writes counties.gpkg (polygons) and county_base.csv (names, state, area, interior point,
    and a CONUS flag for the contiguous 48 states plus DC).
    """
    g = gpd.read_file(f"{raw}/geojson-counties-fips.json")
    g["FIPS"] = g["id"].astype(str).str.zfill(5)
    g = g[["FIPS", "geometry"]].set_crs(4326, allow_override=True)
    # The boundary file predates three FIPS changes: Shannon SD -> Oglala Lakota (2015),
    # Wade Hampton AK -> Kusilvak (2015), Bedford city VA merged into Bedford County (2013).
    g["FIPS"] = g["FIPS"].replace({"46113": "46102", "02270": "02158", "51515": "51019"})
    g = g.dissolve(by="FIPS", as_index=False)

    n = pd.read_csv(f"{raw}/state_and_county_fips_master.csv", dtype={"fips": int})
    n = n[n["state"].notna() & (n["fips"] % 1000 != 0)]
    names = pd.DataFrame(
        {
            "FIPS": n["fips"].astype(str).str.zfill(5),
            "COUNTY_NAME": n["name"],
            "STATE_ABBR": n["state"],
        }
    )
    fixes = pd.DataFrame(
        [
            ("46102", "Oglala Lakota County", "SD"),
            ("02158", "Kusilvak Census Area", "AK"),
            ("35013", "Doña Ana County", "NM"),
        ],
        columns=names.columns,
    )
    names = pd.concat([names, fixes]).drop_duplicates("FIPS", keep="last")
    g = g.merge(names, on="FIPS", how="left")
    g["STATE_FIPS"] = g["FIPS"].str[:2]
    g.loc[g["STATE_FIPS"] == "72", "STATE_ABBR"] = "PR"  # the name list lacks Puerto Rico

    ea = g.to_crs(EA)
    g["AREA_SQKM"] = (ea.area / 1e6).round(2)
    pt = ea.representative_point().to_crs(4326)
    g["LON"], g["LAT"] = pt.x.round(5), pt.y.round(5)
    # Contiguous 48 states plus DC: drop Alaska, Hawaii and the territories.
    g["CONUS"] = ~g["STATE_FIPS"].isin(["02", "15", "60", "66", "69", "72", "78"])

    cols = ["FIPS", "STATE_FIPS", "STATE_ABBR", "COUNTY_NAME", "AREA_SQKM", "LAT", "LON", "CONUS"]
    g = g[cols + ["geometry"]].sort_values("FIPS").reset_index(drop=True)
    g.to_file(f"{out}/counties.gpkg", layer="counties", driver="GPKG")
    g.drop(columns="geometry").to_csv(f"{out}/county_base.csv", index=False)
    print(
        f"rows: {len(g)} | duplicate FIPS: {g['FIPS'].duplicated().sum()} | "
        f"missing names: {g['COUNTY_NAME'].isna().sum()} | CONUS: {g['CONUS'].sum()}"
    )


# ---- datacenters --------------------------------------------------------------------------------
def build_datacenters(atlas, out):
    """Count data centers per county from the IM3 Open Source Data Center Atlas.

    The atlas maps one facility up to three times (campus, building, point), and features on a
    county line appear twice. Each facility is counted once: every campus, buildings not inside
    a campus, and points not inside either. Footprints under 2,000 sq ft (container units,
    server rooms) are dropped. Large = footprint >= 250,000 sq ft (hyperscale size).
    """
    MIN_SQFT, LARGE_SQFT = 2000, 250_000

    def load(layer):
        """Read one atlas layer, drop features repeated across county lines, project to EA."""
        return gpd.read_file(atlas, layer=layer).drop_duplicates("id").to_crs(EA)

    campus, building, point = load("campus"), load("building"), load("point")
    # A 25 m buffer absorbs digitizing slop, so a building drawn just outside its campus
    # outline still counts as part of the campus.
    camp_buf = campus[["geometry"]].assign(geometry=campus.buffer(25))
    in_campus = gpd.sjoin(
        building.assign(geometry=building.representative_point()), camp_buf, predicate="within"
    )["id"]
    building_only = building[~building["id"].isin(in_campus)]
    bldg_buf = building_only[["geometry"]].assign(geometry=building_only.buffer(25))
    poly = gpd.GeoDataFrame(pd.concat([camp_buf, bldg_buf]), crs=EA)
    point_only = point[~point["id"].isin(gpd.sjoin(point, poly, predicate="within")["id"])]

    layers = {"campus": campus, "building": building_only, "point": point_only}
    fac = gpd.GeoDataFrame(
        pd.concat([d.assign(LAYER=k) for k, d in layers.items()], ignore_index=True), crs=EA
    )
    fac["SQFT"] = pd.to_numeric(fac["sqft"], errors="coerce")
    small = fac["SQFT"] < MIN_SQFT  # points have no footprint (NaN) and are kept
    fac = fac[~small]

    c = counties(out)[["FIPS", "geometry"]]
    rep = fac.assign(geometry=fac.representative_point())
    j = gpd.sjoin(rep, c, predicate="within", how="left")
    miss = j["FIPS"].isna()  # points just offshore get the nearest county
    if miss.any():
        j.loc[miss, "FIPS"] = gpd.sjoin_nearest(rep[miss], c, how="left")["FIPS"].values

    keep = {"id": "DC_ID", "name": "DC_NAME", "operator": "OPERATOR", "LAYER": "LAYER",
            "SQFT": "SQFT", "state_abb": "STATE_ABBR", "FIPS": "FIPS", "geometry": "geometry"}
    j[list(keep)].rename(columns=keep).to_crs(4326).to_file(
        f"{out}/datacenters.gpkg", layer="facilities", driver="GPKG"
    )

    agg = j.groupby("FIPS").agg(
        DC_COUNT=("id", "size"),
        DC_CAMPUS_COUNT=("LAYER", lambda s: (s == "campus").sum()),
        DC_LARGE_COUNT=("SQFT", lambda s: int((s >= LARGE_SQFT).sum())),
        DC_TOTAL_SQFT=("SQFT", "sum"),
    )
    counts = ["DC_COUNT", "DC_CAMPUS_COUNT", "DC_LARGE_COUNT"]
    res = base(out, ["FIPS"]).merge(agg.reset_index(), on="FIPS", how="left")
    res = res.fillna(dict.fromkeys(counts + ["DC_TOTAL_SQFT"], 0))
    res[counts] = res[counts].astype(int)
    res["DC_PRESENT"] = (res["DC_COUNT"] > 0).astype(int)
    res["DC_LARGE_PRESENT"] = (res["DC_LARGE_COUNT"] > 0).astype(int)
    res.to_csv(f"{out}/target_datacenters.csv", index=False)
    print(
        f"dropped as < 2,000 sq ft: {int(small.sum())} | kept: "
        f"{fac['LAYER'].value_counts().to_dict()} | counties with a facility: "
        f"{res['DC_PRESENT'].sum()} | moved to nearest county: {int(miss.sum())}"
    )


# ---- electricity --------------------------------------------------------------------------------
def build_electricity(raw, out):
    """Compute county industrial electricity price (cents/kWh) from EIA-861 (2025).

    - Utility price = industrial revenue / sales, bundled rows only (Parts A and D: energy and
      delivery together, so no double counting). Utilities under 1,000 MWh/yr of industrial
      sales are dropped so a tiny co-op can't set a county's price.
    - County price = average over the bundled utilities serving the county (Service Territory
      file), weighted by each utility's industrial sales in the state.
    - Counties with no bundled utility get the state average (ELEC_PRICE_SOURCE says which).
    """
    # Retail-choice states: most load buys from competitive suppliers, so bundled utilities
    # cover only part of the market. Flagged so the analysis can test the effect.
    RETAIL_CHOICE = set("TX OH PA IL NY NJ MD DE DC MA CT RI NH ME MI".split())

    s = pd.read_excel(f"{raw}/Sales_Ult_Cust_2025.xlsx", "States", header=2)
    c = list(s.columns)  # sector blocks repeat; columns 15-17 are industrial, 21-23 total
    s = s.rename(
        columns={c[1]: "UTIL_ID", c[3]: "PART", c[6]: "STATE", c[15]: "IND_REV_K",
                 c[16]: "IND_MWH", c[21]: "TOT_REV_K", c[22]: "TOT_MWH"}
    )
    num = ["IND_REV_K", "IND_MWH", "TOT_REV_K", "TOT_MWH"]
    s[num] = s[num].apply(pd.to_numeric, errors="coerce")
    # State average as EIA computes it: all revenue / all sales, without counting
    # delivery-only (Part C) MWh a second time.
    st = s.assign(MWH=np.where(s["PART"] == "C", 0, s["IND_MWH"])).groupby("STATE")
    state_avg = st["IND_REV_K"].sum() / st["MWH"].sum() * 100

    u = s[s["PART"].isin(["A", "D"])].groupby(["UTIL_ID", "STATE"], as_index=False)[num].sum()
    u = u[u["IND_MWH"] >= 1000].copy()
    u["IND_PRICE_CKWH"] = u["IND_REV_K"] / u["IND_MWH"] * 100  # $K/MWh -> cents/kWh
    u = u[u["IND_PRICE_CKWH"].between(2, 60, inclusive="neither")]

    t = pd.read_excel(f"{raw}/Service_Territory_2025.xlsx", "Counties_States")
    t = t.rename(columns={"Utility Number": "UTIL_ID", "State": "STATE", "County": "COUNTY"})
    t = t[["UTIL_ID", "STATE", "COUNTY"]]

    SUFFIX = re.compile(
        r"\s+(county|parish|borough|census area|city and borough|municipality|municipio)$"
    )

    def norm(name):
        """Normalize a county name so EIA and Census spellings match.

        Removes accents, punctuation, suffixes ("County", "Parish") and spaces, and spells
        out "St" as "saint", so "St. Mary's Parish" and "Saint Marys" match.
        """
        n = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
        n = re.sub(r"\s+", " ", n.replace("'", "").replace(".", " ")).strip()
        n = re.sub(r"^st ", "saint ", re.sub(r"^ste ", "sainte ", SUFFIX.sub("", n)))
        n = re.sub(r"[^a-z ]", "", n)
        city = n.endswith(" city")  # keep the marker for independent cities (VA etc.)
        n = n.replace(" ", "")  # "De Soto" == "DeSoto"
        return n[:-4] + " city" if city else n

    b = base(out)
    b["KEY"] = b["COUNTY_NAME"].map(norm)
    lookup = {}
    for keys in (b["KEY"], b["KEY"].str.replace(" city", "")):
        for st_, k, f in zip(b["STATE_ABBR"], keys, b["FIPS"]):
            lookup.setdefault((st_, k), f)
    t["KEY"] = t["COUNTY"].map(norm)
    t["FIPS"] = [
        lookup.get((st_, k)) or lookup.get((st_, k.replace(" city", "")))
        for st_, k in zip(t["STATE"], t["KEY"])
    ]
    unmatched = t[t["FIPS"].isna()][["STATE", "COUNTY"]].drop_duplicates()
    unmatched.to_csv(f"{out}/qa_eia_unmatched_counties.csv", index=False)

    # Sales-weighted mean price over the utilities serving each county.
    m = t.dropna(subset=["FIPS"]).merge(u, on=["UTIL_ID", "STATE"])
    m["PW"] = m["IND_PRICE_CKWH"] * m["IND_MWH"]
    g = m.groupby("FIPS").agg(PW=("PW", "sum"), W=("IND_MWH", "sum"), N=("UTIL_ID", "nunique"))
    g = pd.DataFrame({"ELEC_IND_PRICE_CKWH": g["PW"] / g["W"], "ELEC_N_UTILITIES": g["N"]})

    res = b[["FIPS", "STATE_ABBR"]].merge(g.reset_index(), on="FIPS", how="left")
    has_price = res["ELEC_IND_PRICE_CKWH"].notna()
    res["ELEC_PRICE_SOURCE"] = np.where(has_price, "county_utilities", None)
    fill = res["ELEC_IND_PRICE_CKWH"].isna()
    res.loc[fill, "ELEC_IND_PRICE_CKWH"] = res.loc[fill, "STATE_ABBR"].map(state_avg)
    res.loc[fill & res["ELEC_IND_PRICE_CKWH"].notna(), "ELEC_PRICE_SOURCE"] = "state_average"
    res["ELEC_IND_PRICE_CKWH"] = res["ELEC_IND_PRICE_CKWH"].round(3)
    res["ELEC_N_UTILITIES"] = res["ELEC_N_UTILITIES"].fillna(0).astype(int)
    res["ELEC_RETAIL_CHOICE_STATE"] = res["STATE_ABBR"].isin(RETAIL_CHOICE)
    res.drop(columns="STATE_ABBR").to_csv(f"{out}/factor_electricity.csv", index=False)
    print(
        f"unmatched county names: {len(unmatched)} |",
        res["ELEC_PRICE_SOURCE"].value_counts(dropna=False).to_dict(),
    )


# ---- grid ---------------------------------------------------------------------------------------
def build_grid(raw, out):
    """Measure grid access from EIA-860 (2025) power plants.

    Power plants stand in for HIFLD substations and lines, which are no longer openly
    published. Plants report the voltage they connect at, so plants tied in at >= 230 or
    345 kV mark the high-voltage backbone. From each county point:

      GRID_GEN_MW_50KM        operating capacity (MW) within 50 km
      GRID_HV_PLANTS_50KM     plants connected at >= 230 kV within 50 km
      GRID_DIST_345KV_KM      km to the nearest plant connected at >= 345 kV
      GRID_PROPOSED_MW_50KM   proposed capacity within 50 km (partly built to serve data
                              centers, so treated as an outcome and left out of the main model)
    """
    pl = pd.read_excel(f"{raw}/2___Plant_Y2025.xlsx", "Plant", header=1)
    kv = ["Grid Voltage (kV)", "Grid Voltage 2 (kV)", "Grid Voltage 3 (kV)"]
    pl[kv + ["Latitude", "Longitude"]] = pl[kv + ["Latitude", "Longitude"]].apply(
        pd.to_numeric, errors="coerce"
    )
    pl["KV_MAX"] = pl[kv].max(axis=1)
    pl = pl.rename(columns={"Plant Code": "PLANT"}).dropna(subset=["Latitude", "Longitude"])

    def capacity(sheet, name):
        """Total nameplate capacity (MW) per plant on one sheet of the generator file."""
        g = pd.read_excel(f"{raw}/3_1_Generator_Y2025.xlsx", sheet, header=1)
        mw = pd.to_numeric(g["Nameplate Capacity (MW)"], errors="coerce")
        return mw.groupby(g["Plant Code"]).sum().rename_axis("PLANT").rename(name)

    pl = pl[["PLANT", "Latitude", "Longitude", "KV_MAX"]]
    pl = pl.merge(capacity("Operable", "MW_OP"), on="PLANT", how="left")
    pl = pl.merge(capacity("Proposed", "MW_PROP"), on="PLANT", how="left")
    pts = to_points(pl.fillna({"MW_OP": 0, "MW_PROP": 0}), "Longitude", "Latitude")

    cp = county_points(out)
    res = within_km(cp, pts, 50).groupby("FIPS").agg(
        GRID_GEN_MW_50KM=("MW_OP", "sum"),
        GRID_HV_PLANTS_50KM=("KV_MAX", lambda s: int((s >= 230).sum())),
        GRID_PROPOSED_MW_50KM=("MW_PROP", "sum"),
    )
    res = res.join(nearest_km(cp, pts[pts["KV_MAX"] >= 345]).rename("GRID_DIST_345KV_KM"))
    res = res.reset_index().round(1)
    res.to_csv(f"{out}/factor_grid.csv", index=False)
    print(f"plants: {len(pts)} | >=345 kV: {int((pts['KV_MAX'] >= 345).sum())}")
    print(res.describe().round(1).T[["50%", "min", "max"]])


# ---- water --------------------------------------------------------------------------------------
def build_water(gdb, out):
    """Score county water and flood risk from WRI Aqueduct 4.0 (CC BY 4.0).

    Aqueduct scores sub-basins 0-5 (higher = more risk). Each county gets the area-weighted
    mean of the basins it overlaps. Scores are used instead of raw values because they share
    one scale worldwide, so users in other countries can supply the same fields.
    """
    FIELDS = {
        "bws_score": "WATER_STRESS", "bwd_score": "WATER_DEPLETION", "iav_score": "WATER_IAV",
        "sev_score": "WATER_SEV", "gtd_score": "WATER_GW_DECLINE", "drr_score": "WATER_DROUGHT",
        "rfr_score": "FLOOD_RIVERINE", "cfr_score": "FLOOD_COASTAL",
        "w_awr_def_tot_score": "WATER_RISK_TOTAL",
    }
    cols = list(FIELDS.values()) + ["WATER_STRESS_2030"]

    basins = gpd.read_file(
        gdb, layer="baseline_annual", where="gid_0 IN ('USA','PRI')",
        columns=["pfaf_id", "gid_0"] + list(FIELDS),
    )
    fut = gpd.read_file(
        gdb, layer="future_annual", columns=["pfaf_id", "bau30_ws_x_s"], read_geometry=False
    )
    fut = fut.drop_duplicates("pfaf_id").rename(columns={"bau30_ws_x_s": "WATER_STRESS_2030"})
    basins = basins.merge(fut, on="pfaf_id", how="left").rename(columns=FIELDS)
    # Valid scores run 0-5; Aqueduct uses -9999 for "no data", which becomes NaN here.
    v = basins[cols].apply(pd.to_numeric, errors="coerce")
    basins[cols] = v.where((v >= 0) & (v <= 5))
    basins = basins.to_crs(EA)
    basins["geometry"] = basins.buffer(0)  # a zero-width buffer repairs invalid polygons

    c = counties(out)[["FIPS", "geometry"]]
    ov = gpd.overlay(c, basins[cols + ["geometry"]], how="intersection", keep_geom_type=True)
    # Area-weighted mean per county, ignoring basins with no value for that field.
    w = ov[cols].notna().mul(ov.area, axis=0)
    total = ov[cols].mul(ov.area, axis=0).groupby(ov["FIPS"]).sum(min_count=1)
    mean = (total / w.groupby(ov["FIPS"]).sum()).round(3)
    res = c[["FIPS"]].merge(mean.reset_index(), on="FIPS", how="left")
    # Groundwater decline is blank across the humid East/Midwest (no measured decline); flag it.
    res["WATER_GW_DECLINE_MISSING"] = res["WATER_GW_DECLINE"].isna() & res["WATER_STRESS"].notna()
    res.to_csv(f"{out}/factor_water.csv", index=False)
    n_ok = res["WATER_STRESS"].notna().sum()
    print(f"basins: {len(basins)} | counties with values: {n_ok} / {len(res)}")


# ---- land ---------------------------------------------------------------------------------------
def build_land(raw, out):
    """Measure county land cost and availability.

    - USDA NASS 2022 Census of Agriculture:
      LAND_AG_VALUE_ACRE   value of land and buildings per farm / acres per farm (greenfield
                           cost; large campuses are mostly built on farm or rural parcels)
      LAND_FARM_SHARE_PCT  land in farms as % of county area (capped at 100: farms are counted
                           where they're headquartered)
    - FHFA land price dataset v4.0 (2024): LAND_RES_VALUE_ACRE, residential land per acre, 2022.
      ~1,050 counties have the yearly panel; the rest use FHFA's 2015-centered cross-section
      scaled by the state's own 2015->2022 change (LAND_RES_SOURCE says which).
    """
    x = pd.ExcelFile(f"{raw}/NASSAgCensusDownload2022_175maps_Links.xlsx")
    econ = pd.read_excel(x, "Economics", dtype={"FIPSTEXT": str})
    farms = pd.read_excel(x, "Farms", dtype={"FIPSTEXT": str})
    n = econ[["FIPSTEXT", "y22_M060_valueNumeric"]].merge(
        farms[["FIPSTEXT", "y22_M002_valueNumeric", "y22_M050_valueNumeric"]], on="FIPSTEXT"
    )
    n = pd.DataFrame(
        {
            "FIPS": n["FIPSTEXT"].str.zfill(5),
            "LAND_AG_VALUE_ACRE": (n["y22_M060_valueNumeric"] / n["y22_M002_valueNumeric"]).round(),
            "LAND_FARM_SHARE_PCT": n["y22_M050_valueNumeric"].clip(upper=100).round(1),
        }
    )

    f = f"{raw}/Land-Prices_2024_20_June.xlsx"

    def fips(s, w=5):
        """Turn numeric FIPS codes into zero-padded text (5 digits for counties, 2 for states)."""
        return s.astype(int).astype(str).str.zfill(w)

    names = "STATE COUNTY FIPS YEAR QTR_STD ACRE_ASIS SHARE PV_STD PV_ASIS".split()
    p = pd.read_excel(f, "Panel Counties", header=1, names=names)
    p = p[p["YEAR"] == 2022].assign(FIPS=lambda d: fips(d["FIPS"]))
    xs = pd.read_excel(f, "Cross-Section Counties ", header=1).iloc[:, [2, 3, 4]]
    xs.columns = ["FIPS", "XS_QTR_STD", "XS_ACRE_ASIS"]
    xs = xs.dropna(subset=["FIPS"]).assign(FIPS=lambda d: fips(d["FIPS"]))
    sp = pd.read_excel(f, "Panel States", header=1).iloc[:, [2, 3, 4, 5]]
    sp.columns = ["SFIPS", "YEAR", "QTR", "ACRE"]
    g = sp.assign(STATE_FIPS=fips(sp["SFIPS"], 2)).pivot_table(
        index="STATE_FIPS", columns="YEAR", values=["QTR", "ACRE"]
    )
    ratio = pd.DataFrame(
        {"R_ACRE": g["ACRE"][2022] / g["ACRE"][2015], "R_QTR": g["QTR"][2022] / g["QTR"][2015]}
    ).reset_index()

    r = (
        base(out, ["FIPS", "STATE_FIPS"])
        .merge(p[["FIPS", "QTR_STD", "ACRE_ASIS"]], on="FIPS", how="left")
        .merge(xs, on="FIPS", how="left")
        .merge(ratio, on="STATE_FIPS", how="left")
    )
    panel = r["ACRE_ASIS"].notna()
    r["LAND_RES_VALUE_ACRE"] = np.where(panel, r["ACRE_ASIS"], r["XS_ACRE_ASIS"] * r["R_ACRE"])
    r["LAND_RES_QTR_ACRE_STD"] = np.where(panel, r["QTR_STD"], r["XS_QTR_STD"] * r["R_QTR"])
    r["LAND_RES_SOURCE"] = np.where(
        panel, "fhfa_panel_2022", np.where(r["LAND_RES_VALUE_ACRE"].notna(), "fhfa_xs_scaled", None)
    )
    vals = ["LAND_RES_VALUE_ACRE", "LAND_RES_QTR_ACRE_STD"]
    r[vals] = r[vals].round(-2)

    res = r[["FIPS"] + vals + ["LAND_RES_SOURCE"]].merge(n, on="FIPS", how="left")
    res.to_csv(f"{out}/factor_land.csv", index=False)
    print(
        res["LAND_RES_SOURCE"].value_counts(dropna=False).to_dict(),
        f"| farmland values: {res['LAND_AG_VALUE_ACRE'].notna().sum()}",
    )


# ---- climate ------------------------------------------------------------------------------------
def build_climate(src, out):
    """Compute cooling demand from NOAA nClimDiv county normals, 1991-2020.

    CLIMATE_CDD_ANNUAL = annual cooling degree days (base 65 F), the sum of the 12 monthly
    normals. nClimDiv uses NCDC's alphabetical state codes (01 Alabama ... 48 Wyoming), not
    FIPS, so they are remapped. Period code 0010 = 1991-2020.
    """
    NCDC = (
        "AL AZ AR CA CO CT DE FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ "
        "NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY"
    ).split()
    code2abbr = {f"{i + 1:02d}": a for i, a in enumerate(NCDC)} | {"50": "AK"}

    b = base(out)
    abbr2fips = b.drop_duplicates("STATE_ABBR").set_index("STATE_ABBR")["STATE_FIPS"].to_dict()
    rows = []
    with open(src) as fh:
        for line in fh:
            p = line.split()
            st = code2abbr.get(p[0][:2])
            if p[0][7:11] == "0010" and st in abbr2fips:
                rows.append((abbr2fips[st] + p[0][2:5], sum(float(v) for v in p[1:13])))
    c = pd.DataFrame(rows, columns=["FIPS", "CLIMATE_CDD_ANNUAL"])
    res = b[["FIPS"]].merge(c, on="FIPS", how="left")
    res["CLIMATE_CDD_ANNUAL"] = res["CLIMATE_CDD_ANNUAL"].round(0)
    res.to_csv(f"{out}/factor_climate.csv", index=False)
    print(
        f"counties parsed: {len(c)} | CONUS missing: "
        f"{res[b['CONUS']]['CLIMATE_CDD_ANNUAL'].isna().sum()}"
    )


# ---- hazards ------------------------------------------------------------------------------------
def build_hazards(raw, out):
    """Build natural hazard factors from FEMA National Risk Index v1.20.0 (December 2025).

    For 12 hazards that matter to a large industrial building:
      HAZ_<X>   NRI risk score (national percentile 0-100)
      HAZF_<X>  annualized frequency (expected events/yr): used by the model. Risk scores scale
                with the value of exposed buildings, so they partly measure development.
    Plus the composites HAZ_RISK_SCORE, HAZ_EAL_SCORE (expected annual loss) and
    HAZ_RESL_SCORE (community resilience).
    """
    HZ = {
        "ERQK": "EARTHQUAKE", "HRCN": "HURRICANE", "TRND": "TORNADO", "IFLD": "INLAND_FLOOD",
        "CFLD": "COASTAL_FLOOD", "WFIR": "WILDFIRE", "HAIL": "HAIL", "ISTM": "ICE_STORM",
        "HWAV": "HEAT_WAVE", "SWND": "STRONG_WIND", "WNTW": "WINTER_WEATHER", "LTNG": "LIGHTNING",
    }
    cols = {"RISK_SCORE": "HAZ_RISK_SCORE", "EAL_SCORE": "HAZ_EAL_SCORE"}
    cols |= {"RESL_SCORE": "HAZ_RESL_SCORE"}
    cols |= {f"{k}_RISKS": f"HAZ_{v}" for k, v in HZ.items()}
    cols |= {f"{k}_AFREQ": f"HAZF_{v}" for k, v in HZ.items()}
    new = list(cols.values())

    n = pd.read_csv(
        f"{raw}/NRI_Table_Counties.csv", dtype={"STCOFIPS": str}, usecols=["STCOFIPS"] + list(cols)
    )
    n = n.rename(columns={"STCOFIPS": "FIPS", **cols})
    b = base(out, ["FIPS"])
    # Add the Connecticut planning-region rows so fill_ct can average them.
    rows = pd.concat([b.merge(n, on="FIPS", how="left"), n[n["FIPS"].str.startswith("091")]])
    filled = fill_ct(rows, new).drop_duplicates("FIPS").drop(columns="CT_FILLED")
    res = b.merge(filled, on="FIPS", how="left")
    # In a scored county, a blank hazard value means the hazard doesn't occur there, so use 0
    hz = [f"HAZ_{v}" for v in HZ.values()] + [f"HAZF_{v}" for v in HZ.values()]
    scored = res["HAZ_RISK_SCORE"].notna()
    res.loc[scored, hz] = res.loc[scored, hz].fillna(0)
    res[new] = res[new].round(4)
    res.to_csv(f"{out}/factor_hazards.csv", index=False)
    print(f"counties with a risk score: {scored.sum()} / {len(res)}")


# ---- population ---------------------------------------------------------------------------------
def build_population(raw, out):
    """Build population and workforce factors from USDA ERS county data (2024 releases).

      POP_2023, POP_DENSITY_SQKM, POP_GROWTH_2020_23 (%), METRO_2023,
      RUCC_2023 (rural-urban code: 1 = big-metro core .. 9 = remote),
      EDU_BACHELORS_PCT, LABOR_FORCE_2023, UNEMP_RATE_2023, MED_HH_INCOME_2022,
      POP_WITHIN_100KM  population of all counties whose center is within 100 km (captures sites
                        near a metro but outside its dense core, where many large campuses sit)
    Connecticut: legacy counties keep their own values where ERS still has them, else the
    planning-region mean (POP_CT_FILLED).
    """

    def read(f, sheet, header, cols):
        """Read one ERS workbook sheet, rename its columns, and zero-pad FIPS."""
        d = pd.read_excel(f"{raw}/{f}", sheet, header=header)
        d = d.rename(columns={d.columns[0]: "FIPS", **cols})
        d["FIPS"] = d["FIPS"].astype(str).str.zfill(5)
        return d

    p = read("PopulationEstimates.xlsx", "Population", 4,
             {"Rural_Urban_Continuum_Code_2023": "RUCC_2023"})
    p = p.assign(
        POP_2023=p["POP_ESTIMATE_2023"].fillna(p["CENSUS_2020_POP"]),
        POP_GROWTH_2020_23=(p["POP_ESTIMATE_2023"] / p["ESTIMATES_BASE_2020"] - 1) * 100,
    )[["FIPS", "POP_2023", "POP_GROWTH_2020_23", "RUCC_2023"]]
    e = read("Education2023.xlsx", "Education 1970 to 2023", 3,
             {"Percent of adults with a bachelor's degree or higher, 2019-23": "EDU_BACHELORS_PCT"})
    u = read("Unemployment2023.xlsx", "Unemployment Med HH Income", 4, {
        "Civilian_labor_force_2023": "LABOR_FORCE_2023",
        "Unemployment_rate_2023": "UNEMP_RATE_2023",
        "Median_Household_Income_2022": "MED_HH_INCOME_2022",
        "Metro_2023": "METRO_2023",
    })
    u = u[["FIPS", "LABOR_FORCE_2023", "UNEMP_RATE_2023", "MED_HH_INCOME_2022", "METRO_2023"]]
    d = p.merge(e[["FIPS", "EDU_BACHELORS_PCT"]], on="FIPS", how="outer")
    d = d.merge(u, on="FIPS", how="outer")
    d = fill_ct(d, [c for c in d.columns if c != "FIPS"])

    b = base(out)
    res = b[["FIPS", "AREA_SQKM"]].merge(d, on="FIPS", how="left")
    res["POP_DENSITY_SQKM"] = res["POP_2023"] / res["AREA_SQKM"]

    # Great-circle (haversine) distance between every pair of county centers
    lat, lon = np.radians(b["LAT"].values), np.radians(b["LON"].values)
    a = (
        np.sin((lat[:, None] - lat) / 2) ** 2
        + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2
    )
    dist_km = 2 * 6371 * np.arcsin(np.sqrt(a))
    res["POP_WITHIN_100KM"] = (dist_km <= 100) @ np.nan_to_num(res["POP_2023"].values)

    res = res.drop(columns="AREA_SQKM").rename(columns={"CT_FILLED": "POP_CT_FILLED"})
    res["POP_CT_FILLED"] = res["POP_CT_FILLED"].fillna(False).astype(bool)
    res = res.round({"RUCC_2023": 0, "METRO_2023": 0, "POP_GROWTH_2020_23": 2,
                     "POP_DENSITY_SQKM": 2, "EDU_BACHELORS_PCT": 1, "UNEMP_RATE_2023": 1})
    res.to_csv(f"{out}/factor_population.csv", index=False)
    print("CONUS counties missing population:", res[b["CONUS"]]["POP_2023"].isna().sum())


# ---- connectivity -------------------------------------------------------------------------------
def build_connectivity(ix_csv, out):
    """Measure distance to internet exchange points (PeeringDB, Nov 11 2026).

      CONN_IX_DIST_KM        km to the nearest IXP location
      CONN_MAJOR_IX_DIST_KM  km to the nearest IXP with >= 50 connected networks
      CONN_IX_COUNT_100KM    distinct IXPs with a location within 100 km
    IXPs are housed in data centers, so this factor is partly an outcome of past siting
    (the strongest reverse-causation risk in the set).
    """
    ix = to_points(pd.read_csv(ix_csv), "LON", "LAT")
    cp = county_points(out)
    near100 = within_km(cp, ix[["IX_ID", "geometry"]], 100)
    res = pd.DataFrame(
        {
            "CONN_IX_DIST_KM": nearest_km(cp, ix),
            "CONN_MAJOR_IX_DIST_KM": nearest_km(cp, ix[ix["IX_NETWORKS"] >= 50]),
            "CONN_IX_COUNT_100KM": near100.groupby("FIPS")["IX_ID"].nunique(),
        }
    )
    res = res.reindex(cp["FIPS"]).rename_axis("FIPS").round(1).reset_index()
    res.to_csv(f"{out}/factor_connectivity.csv", index=False)
    print(f"IX locations: {len(ix)} | distinct IXs: {ix['IX_ID'].nunique()}")


# ---- tax ----------------------------------------------------------------------------------------
def build_tax(out):
    """Flag each state's data center tax treatment (applies to every county in the state).

    Source: NCSL, "Subsidizing Servers: How States Are Competing to Attract Data Centers"
    (2025-2026 statutes), accessed Nov 11 2026. State-level only: incentive thresholds and
    local abatements are not captured.
      TAX_DC_INCENTIVE   dedicated data center tax incentive (38 states)
      TAX_NO_SALES_TAX   no general sales tax, so equipment is untaxed anyway
      TAX_EQUIP_UNTAXED  either of the above
    """
    INCENTIVE = set(
        "AL AZ AR CT FL GA ID IL IN IA KS KY LA MD MA MI MN MS MO MT NE NV NJ NY NC ND OH OK "
        "PA SC TN TX UT VA WA WV WI WY".split()
    )
    NO_SALES_TAX = {"AK", "DE", "MT", "NH", "OR"}
    assert len(INCENTIVE) == 38  # NCSL counts 38 states with a data center incentive

    res = base(out, ["FIPS", "STATE_ABBR"])
    res["TAX_DC_INCENTIVE"] = res["STATE_ABBR"].isin(INCENTIVE).astype(int)
    res["TAX_NO_SALES_TAX"] = res["STATE_ABBR"].isin(NO_SALES_TAX).astype(int)
    res["TAX_EQUIP_UNTAXED"] = res["TAX_DC_INCENTIVE"] | res["TAX_NO_SALES_TAX"]
    res = res.drop(columns="STATE_ABBR")
    res.to_csv(f"{out}/factor_tax.csv", index=False)
    print(res.drop(columns="FIPS").mean().round(3).to_dict())


# ---- assemble -----------------------------------------------------------------------------------
def build_assemble(out):
    """Join every factor_*.csv onto the county map and write the project database."""
    g = gpd.read_file(f"{out}/counties.gpkg", layer="counties")
    for f in [f"{out}/target_datacenters.csv"] + sorted(glob.glob(f"{out}/factor_*.csv")):
        g = g.merge(pd.read_csv(f, dtype={"FIPS": str}), on="FIPS", how="left")

    db = f"{out}/dc_siting.gpkg"
    g.to_file(db, layer="county_master", driver="GPKG")
    fac = gpd.read_file(f"{out}/datacenters.gpkg", layer="facilities")
    fac.to_file(db, layer="dc_facilities", driver="GPKG")
    g.drop(columns="geometry").to_csv(f"{out}/county_master.csv", index=False)

    c = g[g["CONUS"]].drop(columns="geometry")
    dup = g["FIPS"].duplicated().sum()
    print(f"county_master: {g.shape} | CONUS rows: {len(c)} | duplicate FIPS: {dup}")
    print("facilities (CONUS):", int(c["DC_COUNT"].sum()))
    print("blank share (CONUS):", c.isna().mean().round(3)[lambda s: s > 0].to_dict() or "none")


# Step name -> (function, raw download path or None), in the order the steps must run.
ATLAS = "raw/atlas/im3_open_source_data_center_atlas_v2026.11.02.gpkg"
STEPS = {
    "counties": (build_counties, "raw/counties"),
    "datacenters": (build_datacenters, ATLAS),
    "electricity": (build_electricity, "raw/eia861"),
    "grid": (build_grid, "raw/eia860"),
    # US-only extract of Aqueduct 4.0 (same layers, same results). The full global download
    # also works: Aqueduct40_waterrisk_download_Y2023M07D05/GDB/Aq40_Y2023D07M05.gdb
    "water": (build_water, "raw/aqueduct/aqueduct40_us.gpkg"),
    "land": (build_land, "raw/land"),
    "climate": (build_climate, "raw/noaa/climdiv-norm-cddccy-v1.0.0-20261105.txt"),
    "hazards": (build_hazards, "raw/nri"),
    "population": (build_population, "raw/ers"),
    "connectivity": (build_connectivity, "raw/peeringdb/us_ix_facilities.csv"),
    "tax": (build_tax, None),
    "assemble": (build_assemble, None),
}

if __name__ == "__main__":
    chosen = sys.argv[1:] or list(STEPS)
    unknown = [s for s in chosen if s not in STEPS]
    if unknown:
        sys.exit(f"Unknown step(s) {unknown}. Steps: {', '.join(STEPS)}")
    out_dir = os.path.join(ROOT, "output")
    for name in chosen:
        fn, src = STEPS[name]
        print(f"\n=== {name} ===", flush=True)
        fn(os.path.join(ROOT, src), out_dir) if src else fn(out_dir)
