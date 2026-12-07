"""Tests for dcsite.py. Run `pytest` in this folder; uses sample_data/us_counties_sample.gpkg."""

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import dcsite

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(HERE, "sample_data", "us_counties_sample.gpkg")
SCRIPT = os.path.join(HERE, "dcsite.py")


@pytest.fixture(scope="module")
def us():
    """Load the US county sample once for all tests in this module."""
    return dcsite.read_units(SAMPLE)


def _auc(y, s):
    """Return ROC-AUC: the chance a random positive unit outscores a random negative one."""
    y = np.asarray(y)
    s = np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    return (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()


@pytest.mark.parametrize("mode", dcsite.MODES)
def test_every_mode_scores_every_unit(us, mode):
    """Every mode scores every unit, with valid percentiles and ranks and real predictive skill."""
    out, log = dcsite.score(us, mode=mode)
    assert len(out) == len(us)
    assert out["SCORE_PCTL"].between(0, 100).all()
    assert out["SCORE_RANK"].min() == 1
    assert _auc(us["DC_LARGE_PRESENT"], out["SCORE"]) > 0.75  # meaningfully better than chance


def test_us_calibrated_model_matches_published_probabilities(us):
    """US-calibrated probabilities average out to the observed large-facility rate."""
    out, _ = dcsite.score(us, mode="model_large", reference="us")
    assert out["SCORE"].between(0, 1).all()
    assert abs(out["SCORE"].mean() - us["DC_LARGE_PRESENT"].mean()) < 0.01


def test_missing_factors_are_dropped_and_reported(us):
    """Unsupplied factors are listed in the log and the remaining weights sum to 1."""
    keep = ["WATER_STRESS", "POP_DENSITY_SQKM", "GRID_GEN_MW_50KM", "CLIMATE_CDD_ANNUAL"]
    out, log = dcsite.score(us[keep], mode="two_part")
    assert len(log["factors_missing"]) > 20
    assert set(log["site_group_weights_used"]) == {"Water", "Grid", "Climate"}
    assert abs(sum(log["site_group_weights_used"].values()) - 1) < 1e-9


def test_custom_weights_renormalize_and_reject_unknown_groups(us):
    """Custom weights are rescaled to sum to 1, and an unknown group name raises an error."""
    _, log = dcsite.score(us, mode="custom", group_weights={"Grid": 3, "Water": 1})
    assert log["group_weights_used"] == pytest.approx({"Grid": 0.75, "Water": 0.25})
    with pytest.raises(ValueError):
        dcsite.score(us, mode="custom", group_weights={"Power": 1})


def test_balance_bounds(us):
    """A market share outside 0-1 is rejected; a share of 0 scores site quality only."""
    with pytest.raises(ValueError):
        dcsite.score(us, mode="two_part", balance_market=1.5)
    a, _ = dcsite.score(us, mode="two_part", balance_market=0)
    assert np.allclose(a["SCORE_PCTL"], a["SITE_PCTL"].rank(pct=True) * 100)


def test_planning_basis_penalizes_water_stress(us):
    """Planning basis treats water stress as a cost; observed basis keeps its US sign."""
    df = us[["WATER_STRESS"]].copy()
    out, _ = dcsite.score(df, mode="custom", group_weights={"Water": 1}, direction_basis="planning")
    assert df["WATER_STRESS"].corr(out["SCORE"], method="spearman") < -0.99
    out, _ = dcsite.score(df, mode="custom", group_weights={"Water": 1}, direction_basis="observed")
    assert df["WATER_STRESS"].corr(out["SCORE"], method="spearman") > 0.99


def test_blank_hazards_read_as_zero():
    """A blank hazard frequency means the hazard does not occur, not a missing value."""
    df = pd.DataFrame({"HAZF_HURRICANE": [np.nan, 0.0, 0.3], "POP_DENSITY_SQKM": [10, 10, 10]})
    out, _ = dcsite.score(df, mode="custom", group_weights={"Hazards": 1})
    assert out["MISSING_N"].sum() == 0
    assert out["SCORE"].iloc[0] == out["SCORE"].iloc[1] > out["SCORE"].iloc[2]


def test_retrain_roundtrip(us, tmp_path):
    """Retrained weights are written, reloaded and still predict well."""
    p = tmp_path / "w.json"
    new, info = dcsite.fit_weights(us, "DC_LARGE_PRESENT", str(p))
    assert info["n_presence"] == int(us["DC_LARGE_PRESENT"].sum())
    out, log = dcsite.score(us, mode="two_part", weights_path=str(p))
    assert log["weights_version"].endswith("retrained")
    assert _auc(us["DC_LARGE_PRESENT"], out["SCORE"]) > 0.75


def test_validate_flags_problems():
    """Validation flags out-of-range values, text in number fields and missing fields."""
    df = pd.DataFrame({"WATER_STRESS": [1, 7, 2], "TAX_DC_INCENTIVE": ["yes", "no", "yes"]})
    rep, _ = dcsite.validate(df)
    r = rep.set_index("FIELD")
    assert r.loc["WATER_STRESS", "STATUS"] == "check"
    assert "non-numeric" in r.loc["TAX_DC_INCENTIVE", "NOTE"]
    assert r.loc["ELEC_IND_PRICE_CKWH", "STATUS"] == "missing"


def test_case_insensitive_fields(tmp_path):
    """Field names in any letter case are matched to the schema."""
    p = tmp_path / "u.csv"
    df = pd.DataFrame({"water_stress": [1, 2, 3], "Pop_Density_SqKm": [5, 50, 500]})
    df.to_csv(p, index=False)
    df = dcsite.read_units(str(p))
    assert {"WATER_STRESS", "POP_DENSITY_SQKM"} <= set(df.columns)


@pytest.mark.parametrize("ext", [".gpkg", ".geojson", ".csv", ".xlsx"])
def test_write_and_read_back(us, tmp_path, ext):
    """Every supported format round-trips the units and their fields."""
    p = str(tmp_path / f"units{ext}")
    back = dcsite.read_units(dcsite.write_units(us.head(5), p))
    assert len(back) == 5 and "WATER_STRESS" in back.columns


def test_unsupported_format_is_rejected(us, tmp_path):
    """File types the tool cannot handle raise a clear error."""
    with pytest.raises(ValueError, match="Unsupported file type"):
        dcsite.write_units(us.head(5), str(tmp_path / "units.xls"))


def test_hexgrid_covers_boundary(us):
    """Clipped hexagons cover the boundary's full area (Rhode Island at 10 km)."""
    ri = us[us["STATE_ABBR"] == "RI"].dissolve()
    g = dcsite.hexgrid(ri, size_km=10)
    assert len(g) > 5
    # Areas match to within reprojection rounding.
    ri_area = ri.to_crs(5070).area.sum()
    assert abs(g.to_crs(5070).area.sum() - ri_area) / ri_area < 1e-4


def test_cli_end_to_end(tmp_path):
    """The command line scores a file, writes a run log and map, and rejects a bad group."""
    out = str(tmp_path / "scored.gpkg")
    args = [sys.executable, SCRIPT, "score", SAMPLE, out, "--mode", "custom", "--group-weights"]
    r = subprocess.run(args + ["People=0.4,Grid=0.4,Water=0.2", "--map", str(tmp_path / "m.png")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    log = json.load(open(tmp_path / "scored_runlog.json"))
    assert log["mode"] == "custom"
    assert (tmp_path / "m.png").exists()
    r = subprocess.run(args + ["Power=1"], capture_output=True, text=True)
    assert r.returncode != 0 and "Unknown group" in (r.stderr + r.stdout)
