from config_base import *

# =============================================================================
# Europe: 950 near-natural catchments, kinematic-wave routing, Q loss
# =============================================================================
CV_MODE      = "spatial"
LOSS_WEIGHTS = [1.0, 0.0, 0.0, 0.0]      # [q, et, swe, twsa]

# Gauges: fixed list of 950 GRDC gauges (reported upstream area ≥ 100 km²); the minimum of 80 km² keeps those
# whose upstream area on the river network is a little smaller
ROUTING_GAUGE_LIST       = "configs/gauges_europe.txt"
ROUTING_GAUGE_ALLOCATION = os.path.join(DATA_DIR, "MOREDO_Input/gauges/gauge_allocation_min100.csv")
ROUTING_MIN_AREA_KM2     = 80.0

# Time range: spinup 1980 (5 cycles), training 1981–2020 in 12-month TBPTT segments
SPINUP_START_YEAR      = 1980
TRAIN_START_YEAR       = 1981
TRAIN_END_YEAR         = 2020
ROUTING_SEGMENT_MONTHS = 12
ROUTING_SPINUP_CYCLES  = 5

# Training
PARAM_DROPOUT       = 0.0
NUM_EPOCHS          = 50
EARLY_STOP_PATIENCE = 10

# Upstream area as an attribute of the routing parameters
ATTR_NN_COLS = ATTR_NN_COLS + ["upstream_area"]
ATTR_NORM    = {**ATTR_NORM, "upstream_area": (6.0, 2.0)}   # log1p(km²)

# Precipitation: MSWEP v3.16 (0.1°, daily, 1980–2020)
ROUTING_DRIVER_PATHS = {
    **ROUTING_DRIVER_PATHS,
    "P": (os.path.join(DATA_DIR, "MSWEP_0d10/tp/{year}{month:02d}.nc"), "tp"),
}

# Penman–Monteith PET: VPD and wind from ERA5-Land (0.1°)
PET_METHOD      = "pm"
DRIVER_COLS_MAP = {**DRIVER_COLS_MAP, "VPD": "vapour_pressure_deficit", "WIND": "wind_speed_2m"}
INPUT_COLS      = list(DRIVER_COLS_MAP.values())
ROUTING_DRIVER_PATHS = {
    **ROUTING_DRIVER_PATHS,
    "VPD":  (os.path.join(DATA_DIR, "ERA5_Land_0d10/vpd_cf/{year}{month:02d}.nc"), "vpd_cf"),
    "WIND": (os.path.join(DATA_DIR, "ERA5_Land_0d10/ws10/{year}{month:02d}.nc"),   "ws10"),
}
ROUTING_DRIVER_VALID = {**ROUTING_DRIVER_VALID, "VPD": (0.0, 150.0), "WIND": (0.0, 60.0)}   # hPa, m/s at 10 m
ROUTING_DRIVER_CONVERT = {
    **ROUTING_DRIVER_CONVERT,
    "VPD":  (0.1,   0.0),    # hPa → kPa
    "WIND": (0.748, 0.0),    # 10 m → 2 m (FAO-56)
}

# GRACE TWSA (evaluation only)
ROUTING_TWSA_PATH = (os.path.join(DATA_DIR, "GRACE/CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc"),
                     "lwe_thickness")

# Compiled routing sub-steps
ROUTING_COMPILE = True

# Independent evaluation gauges
ROUTING_EXTRA_GAUGES = os.path.join(DATA_DIR, "MOREDO_Input/gauges/gauge_allocation_min100.csv")

# Kinematic wave: 24 sub-steps per day (1 h), learned Manning roughness
ROUTING_N_SUBSTEPS = 24
PARAM_CONFIG = {
    **PARAM_CONFIG,
    "river_manning": ([0.02, 0.2], 'static', TERRAIN_ATTRS + ["upstream_area"]),   # channel roughness (s m^-1/3)
}
