# MOREDO-River

[![License: EUPL v1.2](https://img.shields.io/badge/License-EUPLv1.2-seagreen)](./LICENSE)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-differentiable-ee4c2c.svg)](https://pytorch.org/)

**M**ulti-**O**bservation diffe**R**entiable **E**cohydrology **D**iagn**O**stic Model, with river routing.

## Overview

This repository contains the code accompanying the paper:

> Jiang et al. *Generalizing continental-scale streamflow prediction with differentiable distributed hydrological
> modeling.* In preparation.

MOREDO-River couples a process-based land model, whose parameters are learned by neural networks, with river routing
on a 0.1° river network, and trains the coupled model end to end on daily discharge at river gauges. The repository
includes the model, the training and evaluation scripts, and the configurations of the European experiments.

---

## Directory structure

```
moredo-river/
├── configs/          # configurations: defaults (config_base.py) and the European experiments
├── libs/             # model (land model, parameter networks, river routing), data loading, training
├── scripts/          # training, forward runs and benchmark
├── postprocessing/   # maps and hydrographs of the results
└── requirements.txt
```

---

## Requirements

See `requirements.txt`. Install with:

```bash
pip install -r requirements.txt
```

GPU users should install a CUDA-matched `torch` build (see the note in `requirements.txt`). The Europe example has
~27,000 cells; training needs a GPU with about 80 GB of memory. Smaller domains and shorter segments
(`ROUTING_SEGMENT_MONTHS`) need less.

---

## Running

Run from the repository root. Each run trains and evaluates one (seed, fold); the first run builds a data cache in
`cache/`.

```bash
export MOREDO_DATA_DIR=/path/to/data

# Training and evaluation
PYTHONPATH=. python scripts/train_routing.py --config configs/config_europe_pub.py \
    --fold_id 0 --seed 100 --cv_seed 100 --save_dir results/europe_pub

# Forward run of the trained model
PYTHONPATH=. python scripts/inference_routing.py --config configs/config_europe_pub.py \
    --model_dir results/europe_pub --fold 0 --seed 100 --cv_seed 100 --output_dir results/europe_pub/forward
```

---

## Configuration

A configuration is a Python file. `configs/config_base.py` holds every setting with its default and a comment; other
configs import a parent config and override only what differs:

```python
# configs/config_myregion.py
from config_europe import *

ROUTING_GAUGE_LIST = "configs/gauges_myregion.txt"   # GRDC ids, one per line
SPATIAL_CV_METHOD  = "random"                        # or a .py file defining FOLD_DICT
```

### Input data

The input data are not part of this repository. The data paths in the configs are relative to `MOREDO_DATA_DIR` (or
`DATA_DIR` in `configs/config_base.py`); the files and variables are set in the configs.

---

## Contact

Ideas, questions or bugs?! We would love to hear from you!
- **Issues / feature requests**: [open an issue](https://github.com/hydroshub/moredo-river/issues)
- **Reach us directly**: the model is developed by the [ML4HES](https://www.bgc-jena.mpg.de/en/bgi/ml4hes) group at the Max Planck Institute for Biogeochemistry and ELLIS Unit Jena. Feel free to reach out!

---

## License

MOREDO-River is free and open-source software, licensed under the [European Union Public Licence v1.2 (EUPL)](./LICENSE).

You are free to copy, modify, and redistribute the code, and to use it in both commercial and non-commercial contexts.
If you redistribute a modified version (other than changes made solely for interoperability), you must do so under
the EUPL v1.2 or a compatible licence.

This software is provided in the hope that it will be useful, but **without any warranty**, including, without
limitation, the implied warranties of merchantability or fitness for a particular purpose.

---
**Copyright © 2026** Max Planck Institute for Biogeochemistry
