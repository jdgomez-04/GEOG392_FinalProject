Predicting US Data Center Placement
GEOG 392, Texas A&M University

We built a county database of 1,454 US data centers and 35 siting factors (electricity price, grid access, water, land, climate, natural hazards, tax incentives, population and internet connectivity) from public data. We then modeled which factors best explain where data centers are and scored every county. The results come as an ArcGIS Pro toolbox and as a standalone Python tool.

Folders
- ArcGIS_Toolkit/: the ArcGIS Pro toolbox
- Python_Package/: the same scoring without ArcGIS
- Database_and_Analysis/: the database build, the analysis and their outputs. Raw data is in raw/, with sources listed in raw/README.md.

Packages needed
- Toolbox: ArcGIS Pro 3.x
- Python tool and scripts: Python 3.9+ with numpy, pandas, openpyxl, geopandas, shapely, pyogrio, scikit-learn, matplotlib and pytest. To install them all:

```bash
pip install numpy pandas openpyxl geopandas shapely pyogrio scikit-learn matplotlib pytest
```

How to run
```bash
cd Database_and_Analysis
python scripts/build_database.py   # rebuild the database from raw/
python scripts/analysis.py         # fit the models and write the toolbox weights
```

To use the toolbox, open ArcGIS Pro and go to Catalog → Toolboxes → Add Toolbox → `ArcGIS_Toolkit/DataCenterSiting.pyt`.
