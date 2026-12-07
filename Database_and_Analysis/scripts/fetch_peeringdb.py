"""Build raw/peeringdb/us_ix_facilities.csv (US internet exchange locations) from PeeringDB.

Run from Database_and_Analysis:
  python scripts/fetch_peeringdb.py peeringdb_2_dump_2026_11_11.json   # exact project data
  python scripts/fetch_peeringdb.py                                    # today's live data

For the exact data used in the project, pass CAIDA's archived PeeringDB snapshot for
Nov 11 2026: https://publicdata.caida.org/datasets/peeringdb/2026/11/peeringdb_2_dump_2026_11_11.json
That snapshot reproduces the original file exactly (816 locations, 184 exchanges).
With no argument the live PeeringDB API is used, which changes over time.

One row per (US exchange, US facility it is present in), status "ok" records only:
  IX_ID, FAC_ID, LAT, LON (facility, 4 decimals), IX_NETWORKS (network connections, netixlan)
"""

import json
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "raw", "peeringdb", "us_ix_facilities.csv")

if len(sys.argv) > 1:
    with open(sys.argv[1], encoding="utf-8") as fh:
        dump = json.load(fh)
    get = lambda obj: dump[obj]["data"]
else:
    def get(obj):
        req = urllib.request.Request(f"https://www.peeringdb.com/api/{obj}",
                                     headers={"User-Agent": "geog392-dc-siting"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)["data"]

ok = lambda rows: [r for r in rows if r.get("status") == "ok"]
ix_us = {x["id"] for x in ok(get("ix")) if x.get("country") == "US"}
fac = {f["id"]: (f["latitude"], f["longitude"]) for f in ok(get("fac"))
       if f.get("country") == "US" and f.get("latitude") and f.get("longitude")}
nets = {}
for n in ok(get("netixlan")):
    nets[n["ix_id"]] = nets.get(n["ix_id"], 0) + 1

rows, seen = [], set()
for link in ok(get("ixfac")):
    key = (link["ix_id"], link["fac_id"])
    if key[0] not in ix_us or key[1] not in fac or key in seen:
        continue
    seen.add(key)
    lat, lon = fac[key[1]]
    rows.append(f"{key[0]},{key[1]},{lat:.4f},{lon:.4f},{nets.get(key[0], 0)}")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("IX_ID,FAC_ID,LAT,LON,IX_NETWORKS\n" + "\n".join(rows) + "\n")
print(f"{len(rows)} locations, {len({r.split(',')[0] for r in rows})} exchanges -> {OUT}")
