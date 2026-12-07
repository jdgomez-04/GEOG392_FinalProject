Data Center Siting Toolkit (ArcGIS Pro)
An ArcGIS Pro toolbox that scores areas (counties, districts, a hexagon grid) for how likely they are to attract a data center, using factor weights learned from US data center locations.

Packages needed
ArcGIS Pro 3.x.

How to run
Keep DataCenterSiting.pyt, dc_weights.json and dc_factor_schema.csv in the same folder. In ArcGIS Pro, go to Catalog → Toolboxes → Add Toolbox → DataCenterSiting.pyt. Then run **Validate Inputs**, **Score Suitability** and, optionally, **Retrain Weights**. You can try the tools on sample_data/dc_siting_us_counties.gpkg.
