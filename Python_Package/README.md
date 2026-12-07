dcsite: Data Center Siting in Python
The same scoring as the ArcGIS Pro toolbox, but without ArcGIS. It runs from the command line or as a Python module.

Packages needed
Python 3.9+ with numpy, pandas, openpyxl, geopandas, shapely, pyogrio, matplotlib and pytest.

```bash
pip install numpy pandas openpyxl geopandas shapely pyogrio matplotlib pytest
```

How to run
```bash
python dcsite.py score sample_data/us_counties_sample.gpkg scored.gpkg --map scored.png
python dcsite.py -h   # all commands
pytest                # run the tests
```
