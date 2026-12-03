# Predefined spatial CV folds
#
# FOLD_DICT maps each fold index to the GRDC ids of the TEST gauges of that fold.
# Training and validation gauges are drawn from the remaining gauges (as with SPATIAL_CV_METHOD = "random").
#
# To use this file, set in a config:
#   SPATIAL_CV_METHOD = "configs/spatial_cv_folds_example.py"
# configs/folds_europe_pub.py is the fold file of the Europe example.

FOLD_DICT = {
    0: [6119300, 6122120, 6122210],
    1: [6118165, 6119140, 6122102],
    2: [6119015, 6119030, 6119050],
    3: [6119020, 6119060, 6122101],
    4: [6119040, 6119130, 6122110],
}
