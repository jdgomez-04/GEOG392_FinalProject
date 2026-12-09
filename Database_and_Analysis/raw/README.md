Raw data
These are the exact files used to build the database. A rebuild from them matches `output/`. `SHA256SUMS.txt` lists a checksum for each file.

| Folder | File(s) | Source and version |
|---|---|---|
| `counties/` | `geojson-counties-fips.json`, `state_and_county_fips_master.csv` | [plotly/datasets](https://github.com/plotly/datasets/blob/master/geojson-counties-fips.json), [kjhealy/fips-codes](https://github.com/kjhealy/fips-codes) |
| `atlas/` | `im3_open_source_data_center_atlas_v2026.11.02.gpkg` | IM3 Open Source Data Center Atlas v2026.11.02, PNNL, ODbL ([doi.org/10.57931/17054299](https://doi.org/10.57931/17054299)) |
| `eia861/` | `Sales_Ult_Cust_2025.xlsx`, `Service_Territory_2025.xlsx` | EIA-861, 2025 final ([f8612025.zip](https://www.eia.gov/electricity/data/eia861/zip/f8612025.zip)) |
| `eia860/` | `2___Plant_Y2025.xlsx`, `3_1_Generator_Y2025.xlsx` | EIA-860, 2025 final ([eia8602025.zip](https://www.eia.gov/electricity/data/eia860/xls/eia8602025.zip)) |
| `aqueduct/` | `aqueduct40_us.gpkg` | WRI Aqueduct 4.0, CC BY 4.0 ([zip](https://files.wri.org/aqueduct/aqueduct-4-0-water-risk-data.zip)). A US-only extract of `Aq40_Y2023D07M05.gdb` with the same results |
| `land/` | `NASSAgCensusDownload2022_175maps_Links.xlsx` | USDA NASS 2022 Census of Agriculture ([xlsx](https://www.nass.usda.gov/sites/default/files/publications/agcensus/2022/Online_Resources/Ag_Census_Web_Maps/Data_download/NASSAgCensusDownload2022_175maps_Links.xlsx)) |
| `land/` | `Land-Prices_2024_20_June.xlsx` | FHFA WP 19-01 land prices, June 2024 ([xlsx](https://www.fhfa.gov/document/land-prices_2024_20_june.xlsx)) |
| `noaa/` | `climdiv-norm-cddccy-v1.0.0-20261105.txt` | NOAA nClimDiv county cooling degree day normals 1991 to 2020 ([folder](https://www.ncei.noaa.gov/pub/data/cirs/climdiv/)) |
| `nri/` | `NRI_Table_Counties.csv` | FEMA National Risk Index v1.20, Dec 2025 ([zip](https://www.fema.gov/about/reports-and-data/openfema/nri/v120/NRI_Table_Counties.zip)) |
| `ers/` | `PopulationEstimates.xlsx`, `Education2023.xlsx`, `Unemployment2023.xlsx` | USDA ERS County-Level Data Sets ([page](https://www.ers.usda.gov/data-products/county-level-data-sets/county-level-data-sets-download-data)) |
| `peeringdb/` | `us_ix_facilities.csv` | PeeringDB, Nov 11 2026: run `python scripts/fetch_peeringdb.py` on the [CAIDA snapshot](https://publicdata.caida.org/datasets/peeringdb/2026/11/peeringdb_2_dump_2026_11_11.json) |

State tax incentives (NCSL, "Subsidizing Servers") are written into `build_database.py`, so there is no file for them. The NOAA, ERS and PeeringDB sources replace their files over time, so use these copies for an exact rerun.
