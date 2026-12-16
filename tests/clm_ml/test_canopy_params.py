"""CanopyParams (the parameters passed to the physics) matches clm_ml's parameter list."""

from clm_ml.params import HYDROLOGY_NAMES, PARAM_SPECS, CanopyParams, Params

# Static (selects a code path; in GridInfo) or used only at initialization (the roughness
# ratios: the forcing height of grid runs).
NOT_PASSED = {"c3_photosynthesis", "root_profile_beta", "z0m_to_height_ratio",
              "displacement_to_height_ratio"}  # fmt: skip


def test_fields_are_the_params_yaml_names():
    expected = [s.name for s in PARAM_SPECS if s.name not in NOT_PASSED] + [
        "hydrology",
        "snow",
        "bare_ground",
    ]
    assert sorted(CanopyParams._fields) == sorted(expected)


def test_every_pft_row_carries_the_bare_ground_parameters():
    """In the order of the processes' ``BareGroundParameters``, with params.yaml's values."""
    from clm_ml.params import BARE_GROUND_NAMES

    params = Params.from_yaml("clm6").set_bare_ground(zlnd=0.002)
    bare = params.canopy_params("c4_grass").bare_ground
    assert bare._fields == BARE_GROUND_NAMES
    assert float(bare.zlnd) == 0.002 and float(bare.meier_c) == 70.0


def test_every_pft_row_carries_the_soil_hydrology_parameters():
    """In the order of the processes' ``HydrologyParameters``, with params.yaml's values."""
    params = Params.from_yaml("chats").set_hydrology(fff=0.7)
    hydrology = params.canopy_params("c4_grass").hydrology
    assert hydrology._fields == HYDROLOGY_NAMES
    assert float(hydrology.fff) == 0.7 and float(hydrology.e_ice) == 6.0
