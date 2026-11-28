# Changelog

## 0.1.0

First release.

* Layers `Dense`, `Integrat` and `Activation` that stack with `torch.nn.Sequential`.
* `Integrat` with `heaviside` and `probabilistic_sigmoid` cores, `random`, `heaviside_ring` and
  `probabilistic_sigmoid_ring` initializations and a random connection mask (`enabled_weights_percent`).
* `pyintegrats.phi.small_phi`, φ_s of IIT 4.0 on the GPU, with `float64`, `float32` and `bfloat16` precision
  and the approximate partition schemes `bipartitions`, `cut_one`, `queyranne` and `spectral`.
* `pyintegrats.phi.big_phi`, Φ and the Φ-structure of IIT 4.0 on the GPU, with the analytical sum over
  relations.
* Subsystems of an `Integrat` core with PyPhi's background conditions (fixed on the effect side, averaged
  with the backward TPM on the cause side).
* `Delay` layer, `self_loops` option of `Integrat` and `Population` for training many models at once with
  `torch.vmap`.
* Tests against PyPhi's `feature/iit-4.0` branch.
