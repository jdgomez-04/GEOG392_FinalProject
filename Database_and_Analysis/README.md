Database and Analysis
scripts/build_database.py builds the county database (output/dc_siting.gpkg, output/county_master.csv) from the raw downloads in raw/. scripts/analysis.py fits the models, ranks the factors, scores every county and writes the toolbox's weights.

Packages needed
Python 3.9+ with numpy, pandas, openpyxl, geopandas, shapely, pyogrio, scikit-learn and matplotlib. To install them all:

```bash
pip install numpy pandas openpyxl geopandas shapely pyogrio scikit-learn matplotlib
```

How to run
From this folder:

```bash
python scripts/build_database.py   # all build steps; or name some: ... grid tax assemble
python scripts/analysis.py
```

