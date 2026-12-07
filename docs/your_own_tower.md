# Your own tower

A tower run needs three things: meteorological forcing at the tower, the leaf and stem area
and soil water through the run, and a description of the tower (location, forcing height,
soil, vegetation). Start from the CHATS folder and change it:

```bash
clm-ml new my_tower --from chats7_1day
```

then edit `my_tower/domain.yaml` (the tower) and `my_tower/run.yaml` (dates and files), and
run `clm-ml check my_tower` until it is happy. Paths in the files are relative to the folder.

## 1. The tower: `domain.yaml`

```yaml
type: towers
towers:
  MY_TOWER:                      # any name; it appears in the output file names
    latitude: 38.49              # degrees north
    longitude: -121.84           # degrees east
    measurement_height: 23.0     # forcing (reference) height, m
    soil:
      texture:
        given_as: percentages    # or: class (with texture_class: silty clay loam, ...)
        sand_percent: 10.0
        clay_percent: 35.0
      organic_matter: 50.0       # kg m-3, top 0.5 m
      color_class: 15            # CLM soil colour class, 1 (light) to 20 (dark)
      bedrock_depth: 2.0         # m; null: no bedrock
    patches:
    - pft: broadleaf_deciduous_temperate_tree   # a PFT name from params.yaml
      weight: 1.0                # fraction of the tower's area; weights sum to 1
      canopy_height: 10.0        # m, or pft_default
      root_biomass: 500.0        # fine roots, g m-2
      area_profiles:             # beta distributions of leaf and stem area with height
        leaf_beta: [2.6, 1.3]
        stem_beta: [1.8, 1.3]
      canopy_layers: from_model_yaml
```

**Soil by layers.** Instead of one texture for the whole column, a tower can take the sand,
clay and organic matter of each layer of a CLM surface dataset (`PCT_SAND`, `PCT_CLAY`,
`ORGANIC`, top to bottom); each soil level then gets the layer at its depth, as CTSM maps
them, and organic matter counts at every depth (with one value it counts in the top 0.5 m
only). Use it to give the model the same soil as a CLM run at the tower:

```yaml
    soil:
      texture:
        given_as: layers
        sand_percent_layers: [31.0, 31.0, 31.0, 31.0, 31.0, 32.0, 37.0, 38.0, 40.0, 40.0]
        clay_percent_layers: [19.0, 19.0, 19.0, 19.0, 25.0, 27.0, 25.0, 24.0, 24.0, 24.0]
      organic_matter: [37.9, 37.9, 37.9, 37.9, 14.6, 8.5, 5.0, 4.1, 3.2, 3.2]
```

**Predicted soil water.** With `model.yaml` `soil.water: predicted` the model moves the
soil water itself, with CLM's soil hydrology, instead of reading it at every step. The
runoff then needs two values of the CLM surface dataset at the tower's gridcell, which are
`null` (not given) by default:

```yaml
    soil:
      max_saturated_fraction: 0.38   # FMAX: the largest fraction of the surface that can be saturated, 0 to 1
      slope: 0.5                     # SLOPE: topographic slope, degrees (at least 0.2 is used)
```

The run starts from the soil water the forcing gives at the first step (`H2OSOI`, as for a
prescribed run) or from a restart; after that the soil water of the forcing is not used.
The parameters of the hydrology are in the `hydrology` section of `params.yaml` (CLM's
names and values; they are not per PFT). Output variables: `soil_water_content`,
`soil_liquid_water`, `ground_water_input`, `infiltration`, `surface_runoff`, `drainage`,
`root_water_uptake`, `ground_evaporation`, `saturated_fraction`, `water_table_depth`,
`surface_water`, `surface_water_fraction`, `soil_water_substeps` and
`soil_water_balance_error`. There is no irrigation.

**Freezing soil.** For a tower with frost, add to `model.yaml` and `run.yaml`:

```yaml
soil:                       # model.yaml
  water: predicted
  freeze_thaw: true         # soil water freezes and thaws as in CLM (the default)
forcing:                    # run.yaml
  meteorology:
    snowfall: by_temperature   # snow at 0 C and below, rain at 2 C and above (CLM); default: all rain
```

The run takes the soil's ice at the start from `SOILLIQ` and `SOILICE` of the CLM history
file if it has them, and divides the water by the soil temperature if not. Snow on the
ground forms CLM's snowpack (below; `snow.pack: store` instead keeps it as a store of water
until the soil's heat melts it, so the winter soil is colder than under a snowpack, see
[How the model works](how_the_model_works.md)). More output variables:
`soil_ice`, `snow_on_ground`, `snow_melt`, `soil_phase_change_heat`, `frost_table_depth`,
`perched_water_table_depth`, `perched_drainage`, `ice_runoff`, `ground_sublimation`.

**The snowpack.** With predicted soil water that freezes, snow on the ground forms CLM's
snowpack (`model.yaml` `snow.pack: layers`, the default). Give the tower's soil in
`domain.yaml`:

```yaml
    soil:                   # domain.yaml
      elevation_std: 20.0   # STD_ELEV: standard deviation of the elevation, m (at least 10 is used)
```

The CLM history file must then have `TLAI` and `TSAI` (the leaf and stem area before CLM's
snow buries them): the model buries the canopy under its own snow. A history without them
(for a season without snow, for example) can be used with `snow.pack: store`. The parameters are in the
`snow` section of `params.yaml`. Output variables: `snow_water`, `snow_depth`,
`snow_cover_fraction`, `snow_layers`, `ground_albedo_direct`, `ground_albedo_diffuse`,
`snow_albedo_direct`, `snow_albedo_diffuse`, `snowpack_melt`, `snowpack_refreezing`,
`snowpack_drainage`, `snowpack_sublimation`, `snowpack_unmet_evaporation`,
`snowpack_capping`, `ground_roughness`, `exposed_leaf_area_index`,
`exposed_stem_area_index` and, per layer, `snow_layer_temperature`, `snow_layer_thickness`,
`snow_layer_ice`, `snow_layer_liquid_water`, `snow_layer_grain_radius`.

A tower can have several patches (for example trees and grass), each with its own PFT,
canopy and soil column; the tower's output then has one entry per patch, and a gridcell value
weighted by area. Several towers can run together in one experiment: list them all.

**Bare ground.** A patch `pft: not_vegetated` is bare soil (CLM's PFT 0): its fluxes are
CLM's bare-ground fluxes, without a canopy, and its canopy settings (`canopy_height`,
`root_biomass`, `area_profiles`, `canopy_layers`) are not used:

```yaml
    patches:
    - {pft: c4_grass, weight: 0.6, root_biomass: 300.0}
    - {pft: not_vegetated, weight: 0.4}
```

Its outputs are those of the ground (fluxes, soil, snow, `air_temperature_2m`,
`specific_humidity_2m`), zero for amounts of vegetation (GPP, leaf area, transpiration) and
NaN for properties of a canopy (leaf temperatures, profiles), so a gridcell mean of a flux
includes the bare ground and a mean of a canopy property is the vegetation's.

**Canopy layers.** By default the canopy air is divided into layers of 0.5 m (canopies taller
than 2 m) or 0.1 m, from the ground up to the forcing height, with the same spacing above
the canopy as within it (`model.yaml` `canopy_layers`). A short canopy under a tall tower then
gets very many layers (a 0.5 m grass under a 30 m tower: 300). Give such a patch explicit
counts instead:

```yaml
      canopy_layers: {within: 10, above: 10}
```

Bonan et al. (2021) found 5–10 layers within the canopy enough to reproduce the fluxes of a
finely resolved canopy at forest towers.

## 2. The forcing: `run.yaml`

```yaml
time:
  start: 2007-05-01T00:00
  length: 31 days                # or 1488 steps, or until 2007-06-01T00:00
forcing:
  meteorology:
    files: [forcing/{year}-{month:02d}.nc]   # one file, a list, or a pattern
    interval_seconds: 1800       # time between records
  clm_history:
    file: forcing/my_tower.clm2.h1.nc
    start: 2007-04-01T00:00      # date-time of the history file's first record
```

**Meteorology** is a netCDF file (or files split in time) in the format of CLM's tower
forcing, with dimensions `(time, lat, lon)` of size `(n, 1, 1)` and a `time` variable in
`days since <date>` with a constant interval:

| Variable | Units | |
|---|---|---|
| `TBOT` | K | air temperature at the forcing height |
| `RH` or `QBOT` | % or kg kg-1 | relative or specific humidity |
| `WIND` | m s-1 | wind speed |
| `PSRF` | Pa | surface pressure (101325 Pa if missing) |
| `FSDS` | W m-2 | incident shortwave radiation (or `FSDS_DIRECT` and `FSDS_DIFFUSE`) |
| `FLDS` | W m-2 | incident longwave radiation (computed from air temperature and humidity if missing) |
| `PRECTmms` | mm s-1 | precipitation |
| `ZBOT` | m | forcing height (optional; `domain.yaml` `measurement_height` otherwise) |

The CHATS files in `data/input_files/tower-forcing/CHATS7/` are an example.

**Leaf area, stem area and soil water** are prescribed (soil water can be predicted
instead, see section 1; the file is then read for the first step only). By default they come from a CLM
history file of a CLM run at the tower (one gridcell, at the forcing interval) with `ELAI`,
`ESAI`, `H2OSOI` (20 soil levels, CLM5's layer structure) and `TSOI` (the initial soil
temperature). Alternatively, give daily or monthly files (`vegetation: {source: file, files:
...}` with `LAI` and `SAI`; `soil_water: {source: file, files: ...}` with `H2OSOI`), which
are interpolated between the middles of their intervals. The initial state can also come from
a restart file of an earlier run (`initial_conditions: {source: restart, ...}`).

**CO₂** is 383 ppm by default (CLM-ml v2's value for CHATS 2007). Give another constant
(`co2: {source: constant, ppm: 400}`) or CLM's CO₂ time series file (`co2: {source: file, file:
fco2_datm_....nc}`), read as CLM's data atmosphere reads it: global values, linear in time.

**The model step.** The model runs at 30 minutes by default, split into six 5-minute
sub-steps. If your forcing is hourly, set `interval_seconds: 3600`; the model step
(`model.yaml` `numerics.step_seconds`) must divide the forcing interval, and the forcing is
interpolated to it.

## 3. The plants: `params.yaml`

`params.yaml` holds every parameter of every PFT. Change the values of your tower's PFT there,
or replace the file with another parameter set from
[`src/clm_ml/compsets/params/`](repo:src/clm_ml/compsets/params):

| Parameter set | |
|---|---|
| `chats.yaml` | CLM5 with the walnut values of Bonan, Burns & Patton (2026, Table 2); what `chats7_1day` uses |
| `clm5_defaults.yaml` | CLM5 PFT parameters (the CLM-ml v2 defaults) |
| `clm6.yaml` | CTSM 6.0 parameters (what the 1° grid run uses) |

`clm-ml params ctsm60_params.nc -o params.yaml` writes a complete `params.yaml` from a CLM
parameter file. Every parameter is listed in the [settings reference](reference/settings.md).

## 4. Run

```bash
clm-ml check my_tower
clm-ml run my_tower
python examples/run_tower.py --folder my_tower     # the same, with mean fluxes and a figure
```

Most problems show up in `clm-ml check` (a missing file or variable, a date outside the
forcing). During a run, energy and water conservation are checked after each chunk; a
failure stops the run with a message naming the check.
