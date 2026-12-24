# Data

The point tables, the prediction grid and the per-cell predictions are **not included yet**. They will be deposited with a DOI when the paper is accepted; until then they are available from the corresponding author. Third-party source data remain with their providers.

The scripts look for the files in this folder, or in the folder given by the environment variable `LSM_DATA`:

```
modelling_table_qc119.csv                   primary table: 119 landslides, 151 non-landslide points
modelling_table_151_with_attributes.csv     all 151 landslide cells and the same non-landslide points
boundaries/AOI_boundary_EPSG4326.geojson    study-area boundary
boundaries/BD_Dist.shp, Chittagong.shp      district boundaries (Figure 2 only)
dataset/tables/prediction_grid.csv          factors for all 94,022 cells
dataset/tables/nonlandslide_replicates.csv  20 non-landslide draws
dataset/tables/_sampling_params.json        block-to-fold assignment and sampling limits (included)
dataset/rasters/factor_stack_30m.tif        the 14 factors as one raster (EPSG:32646)
```

`results/tables/grid_predictions_94022cells.csv` is written by `05_deploy_uncertainty.py`. The columns are defined in `DATA_DICTIONARY.csv`. To rebuild the dataset from the source layers with `code/dataset`, set `LSM_RAW` to the folder that contains them.

**Spatial folds.** For fold *k*, test on rows with `spatial_fold` = *k*. Train on the other rows, except those that list *k* in `exclude_from_training_when_testing_fold`. This keeps at least 500 m between training and test points.
