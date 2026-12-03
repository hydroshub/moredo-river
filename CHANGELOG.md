# Changelog

## [0.0.1] - 2026-12-03

- First public pre-release.

## 2026-11-25

First version of MOREDO-River: the differentiable MOREDO land model coupled to a river routing and trained end to
end on gauge discharge.

  ### Model

  - Land model: rain–snow partition, snow pack (degree-day melt, refreezing, liquid water holding), root-zone
    available water with ET = PET · f_wetness · f_phenology (Priestley–Taylor or FAO-56 Penman–Monteith PET),
    fast and slow runoff stores.
  - Parameters are learned by neural networks: constant, static (from catchment attributes), or dynamic (from model
    states or from an LSTM over the drivers).
  - River routing on 0.1° unit catchments: kinematic wave (Manning flow in a rectangular channel,
    roughness learned from terrain attributes and upstream area) or linear reservoir (learned residence time).

  ### Training and evaluation

  - Training on gauge discharge over the whole river network, with truncated backpropagation through time and
    spin-up; spatial cross-validation over gauges.
  - Optional ET and GRACE TWSA constraints.
  - Evaluation: NSE at test gauges and at independent gauges, flood peaks, ET and TWSA.
  - Forward runs of trained models, also on domains larger than the training domain.

  ### Configs

  - `config_base.py` → `config_europe.py` → `config_europe_pub.py`: example setup of 950 European catchments
    (≥ 100 km²) with random 5-fold spatial cross-validation; `config_europe_lr_pub.py`, the same with
    linear-reservoir routing; `config_europe_pub_full.py` for forward runs over all of Europe.
