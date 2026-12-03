from config_europe_pub import *

# Forward runs of the trained models over all land cells of the Europe window (~98k cells)
ROUTING_DOMAIN_BBOX    = (-12.0, 36.0, 35.0, 72.0)  # lon_min, lon_max, lat_min, lat_max
ROUTING_SEGMENT_MONTHS = 3   # shorter segments, less GPU memory
