# =============================================================================
# Default configuration
# =============================================================================
import os

# Root directory of the input data (see "Input data" in README.md); the data paths below are relative to it.
# Set the environment variable MOREDO_DATA_DIR, or edit the default here.
DATA_DIR = os.environ.get("MOREDO_DATA_DIR", "path/to/data")

# -----------------------------------------------------------------------------
# Variable names
#   DRIVER_COLS_MAP : driver key → internal column name (files: ROUTING_DRIVER_PATHS)
#   ATTR_COLS_MAP   : attribute columns used in the model equations
# -----------------------------------------------------------------------------
DRIVER_COLS_MAP = {
    "P":      "total_precipitation_sum",
    "T":      "temperature_2m_mean",
    "RAD_SW": "surface_net_solar_radiation_mean",
    "RAD_LW": "surface_net_thermal_radiation_mean",
    "LAI":    "lai_GIMMS_filled",
}

ATTR_COLS_MAP = {
    "SLOPE":   "slp_dg_sav",
    "LAI_AVG": "lai_avg",   # long-term mean LAI  (also an NN input via ATTR_NN_COLS)
    "LAI_MAX": "lai_max",   # long-term 99th-pct LAI (passthrough only)
    "LAI_MIN": "lai_min",   # long-term  1st-pct LAI (passthrough only)
}

# Potential ET: "pt" (Priestley–Taylor) or "pm" (FAO-56 Penman–Monteith; needs drivers VPD, WIND)
PET_METHOD = "pt"

# Derived — do not edit directly
INPUT_COLS          = list(DRIVER_COLS_MAP.values())

# -----------------------------------------------------------------------------
# Time range
#   SPINUP_START_YEAR : data loading begins here (spinup period)
#   TRAIN_START_YEAR  : spinup ends, CV period begins (= spinup_until)
#   TRAIN_END_YEAR    : data loading ends here
# -----------------------------------------------------------------------------
SPINUP_START_YEAR = 1996
TRAIN_START_YEAR  = 2001
TRAIN_END_YEAR    = 2020

# -----------------------------------------------------------------------------
# Attribute groups
#
#   VEG_ATTRS      : vegetation attributes (land cover fractions + mean LAI)
#   TERRAIN_ATTRS  : terrain / soil / climate attributes
#
#   ATTR_NN_COLS        : all attrs entering the NN as {col}_normed
#   ATTR_PASSTHROUGH_COLS : attrs kept as raw {col} in x for model formula use
#                           (lai_avg is in both — gets lai_avg_normed for NN
#                            AND lai_avg raw for the avai_cap formula)
#   ATTR_COLS           : full list of raw columns to load from CSV (no duplicates)
# -----------------------------------------------------------------------------
VEG_ATTRS = [
    "cover_forest",
    "cover_shrub",
    "cover_grass",
    "cover_crop",
    "cover_others",
    "lai_avg",
]

TERRAIN_ATTRS = [
    "slp_dg_sav",
    "ele_mt_sav",
    "new_cly_pc",
    "new_snd_pc",
    "snw_pc_syr",
    "ari_ix_sav",
]

ATTR_NN_COLS = VEG_ATTRS + TERRAIN_ATTRS

ATTR_PASSTHROUGH_COLS = [
    "lai_avg",
    "lai_max",
    "lai_min",
    "ele_mt_sav",
]

ATTR_COLS = ATTR_NN_COLS + [c for c in ATTR_PASSTHROUGH_COLS if c not in ATTR_NN_COLS]

# -----------------------------------------------------------------------------
# Parameter configuration
#   Each entry: param_name → ([low, high], mode, attrs)
#     mode = 'constant'              → single global learnable scalar
#     mode = 'static'                → MLP(attrs_normed) — time-invariant
#     mode = 'dynamic_physical_state'→ MLP(states_normed, attrs_normed) — updates each step
#     mode = 'dynamic_lstm_state'    → LSTMCell(drivers_normed, attrs_normed) — sequential
#
#   attrs: list of ATTR_NN_COLS names (ignored for 'constant')
# -----------------------------------------------------------------------------
PARAM_CONFIG = {
    "snow_tsnow":      ([-5.0, 0.0],    'static',  TERRAIN_ATTRS),              # snowfall temperature threshold (°C)
    "snow_train":      ([0.0,  5.0],    'static',  TERRAIN_ATTRS),              # rainfall temperature threshold (°C)
    "snow_fmt":        ([0.5,  10.0],   'static',  TERRAIN_ATTRS),              # degree-day melt factor (mm/°C/day)
    "snow_tmelt":      ([-2.5, 2.5],    'static',  TERRAIN_ATTRS),              # melt / refreeze threshold (°C)
    "snow_cfr":        ([0.0,  0.1],    'static',  TERRAIN_ATTRS),              # refreezing coefficient (-)
    "snow_cwh":        ([0.0,  0.2],    'static',  TERRAIN_ATTRS),              # liquid water holding capacity (fraction)
    "split_k":         ([1.0,  6.0],    'dynamic_lstm_state', VEG_ATTRS + TERRAIN_ATTRS),  # runoff fraction = rel_moist ^ split_k
    "avai_cap_base":   ([0.0,  1000.0], 'static',  VEG_ATTRS + TERRAIN_ATTRS), # available water capacity base (mm)
    "avai_wetpoint":   ([0.01, 0.99],   'static',  VEG_ATTRS + TERRAIN_ATTRS), # relative soil moisture at which ET reaches PET
    "avai_stress_exp": ([0.1,  1.0],    'static',  VEG_ATTRS + TERRAIN_ATTRS), # f_wetness stress exponent (<1 convex: wet areas stay near 1)
    "avai_fphen":      ([0.0,  1.0],    'dynamic_lstm_state', VEG_ATTRS + TERRAIN_ATTRS),  # ET phenology factor (LSTM on T, LAI)
    "fast_kf":         ([0.01, 0.50],   'static',  TERRAIN_ATTRS),              # fast-flow recession coefficient
    "fast_k0":         ([0.05, 0.90],   'static',  TERRAIN_ATTRS),              # rate of the fast flow Q0 above theta_uzl
    "theta_uzl":       ([0.0,  30.0],   'static',  TERRAIN_ATTRS),              # storage threshold of the fast flow Q0 (mm)
    "fast_perc":       ([0.0,  10.0],   'static',  TERRAIN_ATTRS),              # percolation rate (mm/day)
    "slow_ks":         ([0.005, 0.2],   'static',  TERRAIN_ATTRS),              # slow-flow recession rate (1/day)
}

# Initial parameter values; parameters not listed start at the middle of their bounds
PARAM_INIT = {"avai_fphen": 0.9}

# Drivers of each dynamic_lstm_state parameter (subset of "P", "T", "RAD", "LAI", "VPD")
LSTM_DRIVERS = {
    "avai_fphen": ["T", "LAI"],
    "split_k":    ["P", "T", "RAD", "LAI"],
}

# LSTM hidden size for dynamic_lstm_state parameters
LSTM_HIDDEN_SIZE = 32

# Dropout in all parameter generators; 0.0 = off
PARAM_DROPOUT = 0.3

# avai_cap calculation mode:
#   "informed" — cap = avai_cap_base * f(LAI) * g(slope) + 50
#   "direct"   — cap is learned directly (avai_cap_base not used)
AVAI_CAP_MODE = "informed"

# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------
NUM_EPOCHS          = 100
LEARNING_RATE       = 1e-2
EARLY_STOP_PATIENCE = 10
MIN_EPOCHS          = 5        # first epoch for model selection and early stopping
LOSS_WEIGHTS        = [1.0, 1.0, 1.0, 1.0]  # [q, et, swe, twsa]
LOSS_TYPE           = "nse_star"            # "nse_star" (per-basin NSE*) or "nse_pooled"
NSE_STAR_EPS        = {"q": 0.1, "et": 0.1, "swe": 1, "twsa": 1}  # added to per-basin std
CV_MODE             = "spatial"             # "spatial" or "temporal"
NUM_FOLDS           = 5
SPATIAL_CV_METHOD   = "random"              # "random"  or  path to a .py file defining FOLD_DICT
SPATIAL_CV_SEED     = 42                    # seed of the fold assignment

# -----------------------------------------------------------------------------
# River routing (scripts/train_routing.py, scripts/inference_routing.py)
#   Cells are the 0.1° unit catchments of the river network; the domain is the union of the
#   upstream basins of the selected GRDC gauges.
#   ROUTING_SCHEME : "lr" (linear reservoir, needs "river_lag_days" in PARAM_CONFIG)
#                    "kw" (kinematic wave, needs "river_manning" in PARAM_CONFIG)
# -----------------------------------------------------------------------------
ROUTING_SCHEME         = "kw"  # "kw" or "lr"
ROUTING_COMPILE        = False # True: torch.compile each routing sub-step (less GPU memory)
ROUTING_CHECKPOINT     = False # True: gradient checkpointing (less GPU memory)
ROUTING_N_SUBSTEPS     = 12    # routing sub-steps per day
ROUTING_SEGMENT_MONTHS = 12    # TBPTT segment length (months)
ROUTING_SPINUP_CYCLES  = 1     # passes over the spinup segments per run
ROUTING_INIT_MODEL     = None  # None = random init; or a trained .pt
ROUTING_TRAIN_PARAMS   = None  # None = train all; or a list, e.g. ["river_manning"]

# ET loss on all cells (weight: LOSS_WEIGHTS[1])
ROUTING_ET_PATH       = None        # daily ET (mm/day); None = no ET
ROUTING_ET_START_YEAR = 2001        # first year with ET
ROUTING_ET_RESOLUTION = "daily"     # "daily" or "monthly"

# TWSA loss on the GRACE pixels (weight: LOSS_WEIGHTS[3])
ROUTING_TWSA_PATH      = None          # GRACE (path, variable); None = no TWSA
ROUTING_TWSA_SCALE     = 10.0          # to mm (CSR / JPL mascons: cm)
ROUTING_TWSA_MIN_COVER = 0.5           # min fraction of the pixel land area in the domain
ROUTING_TWSA_BASELINE  = (2004, 2009)  # baseline years of the TWSA anomaly (evaluation)
ROUTING_TWSA_AGG_DEG   = None          # averaging block size (°); None = GRACE grid

# FLUXNET ET at site cells (single cells, no routing; replaces ROUTING_ET_PATH in the ET loss)
ROUTING_SITE_LIST  = None   # txt file of FLUXNET site names; None = no sites
ROUTING_SITE_ET_NC = os.path.join(DATA_DIR, "FLUXNET/fluxnet_merged.nc")
ROUTING_SITE_INFO  = os.path.join(DATA_DIR, "FLUXNET/fdk_site_info.csv")
ROUTING_SITE_FOLDS = None   # fold file: FOLD_DICT of test site names per fold
ROUTING_VAL_TARGET = "q"    # early stopping on "q", "et" or "train"
ROUTING_SITE_VAL   = 3      # with ROUTING_VAL_TARGET "et": validation sites per fold

# Gauge selection
ROUTING_GAUGE_LIST   = None    # None = criteria below; or a txt file of GRDC ids
ROUTING_BBOX         = None    # (lon_min, lon_max, lat_min, lat_max), or a list
ROUTING_MIN_AREA_KM2 = 1000.0  # drop gauges with smaller (reported and allocated) drainage area
ROUTING_MAX_AREA_KM2 = None    # drop gauges with larger drainage area; None = no limit
ROUTING_AREA_TOL     = 0.2     # max relative error of the allocated vs reported drainage area
ROUTING_MIN_DAYS     = 730     # min observed days in TRAIN_START_YEAR–TRAIN_END_YEAR

# Region for forward runs (scripts/inference_routing.py --override); cells and their upstream cells
ROUTING_DOMAIN_COUNTRIES = None   # Natural Earth country names, e.g. ["Germany"]
ROUTING_DOMAIN_BBOX      = None   # or (lon_min, lon_max, lat_min, lat_max)
ROUTING_DOMAIN_EXTRA_BASINS = False   # True: add the upstream basins of ROUTING_EXTRA_GAUGES
ROUTING_COUNTRIES_SHP    = os.path.join(DATA_DIR, "NaturalEarth/cultural/ne_10m_admin_0_countries.shp")

# Independent evaluation gauges (gauge-allocation CSV); None = none
ROUTING_EXTRA_GAUGES = None

# River network, gauge discharge (m³/s) and gauge → cell allocation
ROUTING_PARAMETERS_NC    = os.path.join(DATA_DIR, "MOREDO_Input/river_network/parameters_new.nc")
ROUTING_GAUGE_Q_NC       = os.path.join(DATA_DIR, "Caravan_Qual/GRDC_daily_merged.nc")
ROUTING_GAUGE_ALLOCATION = os.path.join(DATA_DIR, "MOREDO_Input/gauges/gauge_allocation.csv")

# Static attributes at the cell centres (each column from the first file that has it)
ROUTING_ATTR_PATHS = [
    os.path.join(DATA_DIR, "MOREDO_Input/static_attributes_0d10.nc"),  # 0.1°
]

# Drivers at the cell centres (daily, 0.1°)
# Each entry is either:
#   "path_template"             — file is a single-variable DataArray
#   ("path_template", "varname")— file is a Dataset; varname selects the variable
# Use {year} and {month:02d} as placeholders in path_template.
ROUTING_DRIVER_PATHS = {
    "P":      (os.path.join(DATA_DIR, "ERA5_Land_0d10/tp/{year}{month:02d}.nc"),               "tp"),
    "T":      (os.path.join(DATA_DIR, "ERA5_Land_0d10/t2m/{year}{month:02d}.nc"),              "t2m"),
    "RAD_SW": (os.path.join(DATA_DIR, "ERA5_Land_0d10/ssr/{year}{month:02d}.nc"),              "ssr"),
    "RAD_LW": (os.path.join(DATA_DIR, "ERA5_Land_0d10/str/{year}{month:02d}.nc"),              "str"),
    "LAI":    (os.path.join(DATA_DIR, "LAI_gimms4g_0d10/LAI_daily_{year}_{month:02d}.nc"), "LAI"),
}

# Valid range per driver in file units; values outside are treated as missing
ROUTING_DRIVER_VALID = {}
# To model units: value = file_value * scale + offset
ROUTING_DRIVER_CONVERT = {
    "T":      (1.0,       -273.15),  # K → °C
    "RAD_SW": (1.0/86400,  0.0),     # J/m²/day → W/m²
    "RAD_LW": (1.0/86400,  0.0),     # J/m²/day → W/m²
}


# -----------------------------------------------------------------------------
# Fixed normalization: x_norm = (x - offset) / scaler
# Not fitted to training data — better for global extrapolation.
# -----------------------------------------------------------------------------

# Processed drivers (P, T, RAD = RAD_SW + RAD_LW, LAI)
DRIVER_NORM = {
    "P":   (0.0, 10.0),    # mm/day
    "T":   (10.0, 10.0),   # °C
    "RAD": (90.0, 60.0),   # W/m²   (net SW + LW)
    "LAI": (1.2, 1.5),     # m²/m²
    "VPD": (0.4, 0.4),     # kPa    (PET_METHOD "pm")
}

# Static NN attributes (ATTR_NN_COLS = VEG_ATTRS + TERRAIN_ATTRS)
ATTR_NORM = { # based on HydroATLAS
    # VEG_ATTRS
    "cover_forest":  (0.0, 100.0),   # fraction [0, 1]
    "cover_shrub":   (0.0, 100.0),   # fraction [0, 1]
    "cover_grass":   (0.0, 100.0),   # fraction [0, 1]
    "cover_crop":    (0.0, 100.0),   # fraction [0, 1]
    "cover_others":  (0.0, 100.0),   # fraction [0, 1]
    "lai_avg":       (1.2, 1.4),     # m²/m²
    # TERRAIN_ATTRS
    "slp_dg_sav":    (46.7, 53.9),   # degree * 10
    "ele_mt_sav":    (21.4, 13.2),   # sqrt(m) (sqrt applied before normalization)
    "new_cly_pc":    (26.9, 8.8),    # % clay
    "new_snd_pc":    (42.9, 12.4),   # % sand
    "snw_pc_syr":    (27.1, 31.7),   # % snow cover
    "ari_ix_sav":    (106.7, 177.8), # aridity index * 100
}

# Physical state stores (S_SNOW, S_AVAI, S_FAST, S_SLOW) — used by dynamic_physical_state params
STATE_NORM = {
    "S_SNOW": (0.0, 100.0),   # mm
    "S_MELTWATER": (0.0, 10.0),   # mm, liquid water in the snowpack
    "S_AVAI": (0.0, 100.0),   # mm
    "S_FAST": (0.0, 100.0),   # mm
    "S_SLOW": (0.0, 100.0),   # mm
}