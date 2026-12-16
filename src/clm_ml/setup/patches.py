"""Every patch's constants and initial state: :func:`build_patches`.

From the domain (``clm_ml.domain.Domain``: gridcells, patches, soil columns), the parameters
(``clm_ml.params.Params``), the model options (``clm_ml.config.ModelConfig``) and the first
step's forcing, with the Fortran setup's arithmetic (``clm_ml.setup.soil``,
``clm_ml.setup.canopy``). Arrays have a leading patch axis.

Fortran reference: CLM-ml v2 ``CLMml_driver.F90`` (``TowerVeg``, ``SoilInit``,
``init_acclim``), ``initVerticalMod.F90``, ``SoilStateInitTimeConstMod.F90``,
``SurfaceAlbedoMod.F90``, ``MLinitVerticalMod.F90``.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from clm_ml.setup import canopy, soil
from clm_ml.state import CanopyState, PatchLayers, SoilState, State
from clm_ml.step import PatchConstants


class PatchSetup(NamedTuple):
    """The patches set up (NumPy, leading patch axis)."""

    constants: PatchConstants
    state: State  # before the first step
    c3: np.ndarray  # (P,) bool: C3 photosynthesis (static per group of patches)
    pft: np.ndarray  # (P,) int: the PFT (row of the parameter table)
    soil_depth: np.ndarray  # (P, nlevgrnd) soil node depths, m (output metadata)
    bare: np.ndarray = None  # (P,) bool: bare ground (PFT 0; static per group of patches)


def empty_snow_state(n_p: int):
    """A snowpack of ``n_p`` patches without snow (:class:`clm_ml.state.SnowState`)."""
    from clm_ml.processes.snow import NLEVSNO
    from clm_ml.state import SnowState

    one, levels = np.zeros(n_p), np.zeros((n_p, NLEVSNO))
    return SnowState(
        n_layers=one.copy(), thickness=levels.copy(), ice=levels.copy(),
        liquid_water=levels.copy(), temperature=levels.copy(), grain_radius=levels.copy(),
        depth=one.copy(), covered_fraction=one.copy(), integrated_snowfall=one.copy(),
        melt_since_snowfall=one.copy(), drainage=one.copy(),
    )  # fmt: skip


def patch_heights(domain) -> np.ndarray:
    """The forcing (reference) height of each patch, m: the patch's own measurement height
    when the domain has one per patch (grid runs), else its gridcell's (30 m if missing, as
    Fortran ``TowerMetMod``)."""
    p = domain.patches
    if p.measurement_height is not None:
        return np.asarray(p.measurement_height, dtype=float)
    h = np.asarray(domain.gridcells.measurement_height, dtype=float)[p.gridcell_index]
    return np.where(np.isnan(h) | (np.round(h) == -999), 30.0, h)


def build_patches(domain, params, config, first: dict, acclimation_steps: float = 0.0):
    """The :class:`PatchSetup` of every patch of ``domain``.

    ``first``: per patch (P,) values of the first step: ``uref`` (m/s), ``tref`` (K),
    ``qref`` (kg/kg), ``pref`` (Pa), ``pco2`` (Pa) of the forcing; ``tsoi`` (P, nlevgrnd) the
    initial soil temperature (K); ``tacclim`` (P,) the initial acclimation temperature (K).
    ``acclimation_steps``: the steps the initial acclimation temperature counts for (0: the
    first step's update sets it to that step's air temperature, which it already is).

    A bare-ground patch (PFT 0) gets the arrays of every patch: a placeholder layer grid (two
    layers about :data:`clm_ml.setup.tables.BARE_GROUND_GRID_HEIGHT`) with no layer
    in use (``n_layers`` 0, which marks the patch as bare in the outputs), no roots, and the
    canopy state of that grid, which its step carries unchanged."""
    pt, cols = domain.patches, domain.columns
    pft = np.asarray(pt.pft_index, dtype=int)
    gi, ci = np.asarray(pt.gridcell_index, dtype=int), np.asarray(pt.column_index, dtype=int)
    n_p = len(pft)
    bare = pft == 0
    layers_cfg = config.canopy_layers
    max_layers = int(layers_cfg.max_layers)

    # vegetation (TowerVeg, getPADparameters)
    htop = canopy.canopy_heights(pt.canopy_height, pft)
    root = np.where(bare, 1.0, np.asarray(pt.root_biomass, dtype=float))  # bare: unused
    if not (root > 0.0).all():  # NaN: missing
        bad = [int(i) for i in np.flatnonzero(~(root > 0.0))]
        raise ValueError(f"patches {bad}: root biomass must be given and positive (TowerVeg)")
    lai_b, sai_b = canopy.area_profile_parameters(
        pt.leaf_area_profile_beta, pt.stem_area_profile_beta, pft
    )
    own = np.asarray(pt.n_layers_within, dtype=int) > 0
    counts = layers_cfg.layer_counts  # model.yaml: explicit counts, or from the spacing (0)
    model_within, model_above = (0, 0) if isinstance(counts, str) else (counts.within, counts.above)
    within = np.where(own, pt.n_layers_within, model_within).astype(int)
    above = np.where(own, pt.n_layers_above, model_above).astype(int)
    # bare ground's placeholder grid: one layer below and one above its height
    within, above = np.where(bare, 1, within), np.where(bare, 1, above)
    zref = patch_heights(domain)
    grid = canopy.vertical_structure(
        zref, htop, lai_b, sai_b, within, above, max_layers, float(layers_cfg.dz_tall),
        float(layers_cfg.dz_short), float(layers_cfg.tall_canopy_threshold),
        float(layers_cfg.merge_thin_layers_below),
    )  # fmt: skip

    # soil (initVertical, SoilStateInitTimeConst, SurfaceAlbedoInitTimeConst)
    nlevsoi, nlevgrnd = soil.NLEVSOI, soil.NLEVGRND
    z, dz, zi = soil.soil_layers()
    nbed_col = soil.bedrock_index(np.asarray(cols.bedrock_depth, dtype=float), zi, nlevsoi)
    if cols.sand_percent_layers is not None:  # a texture per level, from surface-data layers
        sand, clay, organic = soil.texture_profile(
            cols.sand_percent_layers, cols.clay_percent_layers, cols.organic_matter_layers, z,
            nlevsoi,
        )  # fmt: skip
    else:
        sand = np.asarray(cols.sand_percent, dtype=float)
        clay = np.asarray(cols.clay_percent, dtype=float)
        # a missing organic matter content (NaN) is passed on as -999
        organic = np.where(np.isnan(cols.organic_matter), -999.0, cols.organic_matter)
    props = soil.soil_properties(sand, clay, organic, list(cols.texture_class), z, nlevsoi)
    albsat, albdry = soil.soil_albedos(cols.color_class)
    beta = np.asarray(params.values["root_profile_beta"], dtype=float)[pft]
    nbed = nbed_col[ci]
    rootfr = soil.root_fractions(np.where(bare, 0.9, beta), zi, nbed, nlevsoi)
    rootfr = np.where(bare[:, None], 0.0, rootfr)  # bare ground: no roots

    def per_patch(a):
        return np.broadcast_to(a, (n_p,) + np.shape(a)).copy()

    # Predicted soil water: the largest saturated fraction and the slope (CLM uses at least
    # 0.2 degrees). Where they are not given (only predicted soil water needs them, and a
    # run with it refuses to start without) the constants hold 0 and the smallest slope.
    def column_value(values, missing):
        v = np.full(len(nbed_col), np.nan) if values is None else np.asarray(values, dtype=float)
        return np.where(np.isfinite(v), v, missing)[ci]

    wtfact = column_value(cols.max_saturated_fraction, 0.0)
    topo_slope = np.maximum(column_value(cols.slope, soil.MIN_SLOPE), soil.MIN_SLOPE)
    # The snowpack: the elevation's spread (CLM uses at least 10 m) and short vegetation
    # (grasses and crops, PFT 12 and above, buried by their bending)
    topo_std = column_value(cols.elevation_std, 10.0)
    short_vegetation = pft >= 12

    g = domain.gridcells
    constants = PatchConstants(
        layers=PatchLayers(
            n_layers=np.where(bare, 0, grid["n_layers"]).astype(grid["n_layers"].dtype),
            n_within=np.where(bare, 0, grid["n_within"]).astype(grid["n_within"].dtype),
            first_leafy=np.where(bare, 0, grid["first_leafy"]).astype(grid["first_leafy"].dtype),
            dz=grid["dz"],
            zs=grid["zs"],
            zw=grid["zw"],
        ),
        dlai_frac=grid["dlai_frac"],
        dsai_frac=grid["dsai_frac"],
        zref=zref.astype(float),
        ztop=htop.astype(float),
        root_biomass=root,
        rootfr=rootfr,
        dz=per_patch(dz),
        z=per_patch(z),
        zi=per_patch(zi[1:]),
        soil_dz=per_patch(z[0] - zi[0]),
        nbedrock=nbed.astype(np.int32),
        **{k: props[k][ci] for k in ("watsat", "sucsat", "bsw", "hksat", "tkmg", "tkdry", "csol")},
        albsat=albsat[ci],
        albdry=albdry[ci],
        latdeg=np.asarray(g.latitude, dtype=float)[gi],
        londeg=np.asarray(g.longitude, dtype=float)[gi],
        wtfact=wtfact,
        topo_slope=topo_slope,
        topo_std=topo_std,
        short_vegetation=short_vegetation,
    )

    # initial state (initVerticalProfiles, SoilInit, init_acclim)
    init = canopy.initial_canopy_state(
        grid["n_layers"], max_layers, first["uref"], np.zeros(n_p), first["tref"],
        first["qref"], first["pref"], first["pco2"],
    )  # fmt: skip
    state = State(
        canopy=CanopyState(
            air_temperature=init["air_temperature"],
            vapor_pressure=init["vapor_pressure"],
            co2=init["co2"],
            leaf_temperature=init["leaf_temperature"],
            leaf_water_potential=init["leaf_water_potential"],
            intercepted_water=init["intercepted_water"],
            ground_temperature=init["ground_temperature"],
            acclimation_temperature=np.asarray(first["tacclim"], dtype=float),
            acclimation_steps=np.full(n_p, float(acclimation_steps)),
        ),
        # the soil water of a run with predicted soil water is set from the first step's
        # forcing once the forcing can be read (clm_ml.driver.initial_soil_water)
        soil=SoilState(
            temperature=np.asarray(first["tsoi"], dtype=float)[:, :nlevgrnd],
            liquid_water=np.zeros((n_p, nlevsoi)),
            surface_water=np.zeros(n_p),
            water_table_depth=np.zeros(n_p),
            ice=np.zeros((n_p, nlevsoi)),
            snow=np.zeros(n_p),
            frost_table_depth=np.zeros(n_p),
            perched_water_table_depth=np.zeros(n_p),
            excess_ice=np.zeros((n_p, nlevsoi)),
        ),
        # no snow at the start (model.yaml snow.pack: layers; unchanged otherwise)
        snow=empty_snow_state(n_p),
    )
    c3 = np.round(np.asarray(params.values["c3_photosynthesis"], dtype=float)[pft]) == 1
    return PatchSetup(constants, state, c3 & ~bare, pft, per_patch(z), bare)
