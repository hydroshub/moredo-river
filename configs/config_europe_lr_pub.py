from config_europe_pub import *

# Europe with linear-reservoir routing (learned residence time per cell)
ROUTING_SCHEME = "lr"

PARAM_CONFIG = {k: v for k, v in PARAM_CONFIG.items() if k != "river_manning"}
PARAM_CONFIG["river_lag_days"] = ([0.005, 5.0], 'static', TERRAIN_ATTRS + ["upstream_area"])   # days
