# PyIntegrats

[Русская версия](README.ru.md)

**PyIntegrats** is a PyTorch library for *Integrats*: recurrent networks whose core consists of binary
(0/1) stochastic or threshold nodes, so that the core can be analysed with Integrated Information Theory
(IIT 4.0) while it is trained with ordinary gradient descent.

It has two parts.

* **Layers** (`Dense`, `Integrat`, `Activation`) that stack with `torch.nn.Sequential` like any other
  PyTorch module.
* **`pyintegrats.phi`**, a GPU re-implementation of the IIT 4.0 measures of
  [PyPhi](https://github.com/wmayner/pyphi). It gives the system integrated information **φ_s** and the
  structure integrated information **Φ** (with all distinctions and the sum over all relations) and matches
  PyPhi's `feature/iit-4.0` branch to 1e-8, while being orders of magnitude faster.

```python
import torch
from pyintegrats import Dense, Integrat, Activation

model = torch.nn.Sequential(
    Dense(1, 6),
    Integrat(6, activation="probabilistic_sigmoid", initialization="probabilistic_sigmoid_ring"),
    Activation("sigmoid"),
    Dense(6, 1),
    Activation("sigmoid"))

outputs = model(torch.rand(32, 10, 1))                 # (batch, time, features)

core = model[1]
state = core.last_states[0, -1]                        # the 0/1 state of the core on the last tick
print(core.get_small_phi(state))                       # φ_s
print(core.get_big_phi(state))                         # Φ
```

## Installation

```bash
pip install pyintegrats
```

PyIntegrats needs PyTorch 2.1 or newer. For the GPU install a CUDA build of PyTorch first, as described on
[pytorch.org](https://pytorch.org/get-started/locally/), for example

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu130
```

PyPhi is **optional**. It is only used by the `*_pyphi` methods and the tests that cross-check the results.
PyPhi with IIT 4.0 is not on PyPI, it is installed from GitHub (it supports Python up to 3.10)

```bash
pip install "git+https://github.com/wmayner/pyphi@feature/iit-4.0"
```

## The Integrat layer

On every tick each core node listens to the whole core at the previous tick and to the previous layer at
this tick

```
z(t) = W s(t-1) + b + x(t)
s(t) = activation(z(t))        # 0 or 1
```

`Integrat.forward` returns `z` for every tick, so the next layer decides how to read the core. With
`Activation("sigmoid")` it reads the probabilities `σ(z)`, with `Activation("probabilistic_sigmoid")` it reads
samples. The 0/1 states themselves are kept in `last_states`.

| argument | meaning |
|---|---|
| `activation` | `"probabilistic_sigmoid"` (a node turns on with probability σ(z)) or `"heaviside"` (z > 0) |
| `initialization` | `"random"`, `"heaviside_ring"` or `"probabilistic_sigmoid_ring"` |
| `ring_probability` | for `"probabilistic_sigmoid_ring"`, the probability that a node copies its ring neighbour |
| `enabled_weights_percent` | percentage of core connections that exist, the others stay 0 and are never trained |
| `use_probabilities` | nodes pass σ(z) to each other instead of samples (a deterministic RNN) |
| `self_loops` | whether a node may listen to itself (default `True`) |

Gradients go through the binary nodes with a straight-through estimator. `probabilistic_sigmoid` uses the
derivative of σ(z), `heaviside` uses the surrogate derivative 1 / (1 + (πz)²).

Ring initializations make every node copy its neighbour, so information circulates around the core
from the start. `"probabilistic_sigmoid_ring"` with `ring_probability=0.999` sets the ring weight to
2·logit(0.999) ≈ 13.8 and the bias to half of it with a minus sign.

### Delay and Population

`Delay(1)` shifts a sequence by one tick, so `Integrat, Activation("sigmoid"), Delay(1), Dense` gives a readout
that sees the core of the previous tick. `Population(models)` stacks many models of the same shape and trains
them together on the GPU with `torch.vmap`, each with its own weights, samples and optimizer state, which is
how a study with hundreds of tiny integrats becomes fast. `population.member(index)` returns an ordinary model
with the current weights of one member, for example to measure its φ.

## Measuring integrated information

```python
core.get_small_phi(state, background_inputs)                        # φ_s of the whole core
core.get_small_phi(state, background_inputs, subsystem_nodes=(0, 2, 3))
core.get_big_phi(state, background_inputs, return_details=True)     # Φ-structure as a dict
core.get_big_phi_pyphi(state, background_inputs)                    # the same through PyPhi, for checking
```

`background_inputs` is what the previous layer sends to the core, for example `model[0](zeros)` on a silent
tick. It is held constant while the transition probability matrix (TPM) of the core is built. For a
subsystem the other core nodes are fixed in their current state on the effect side, and on the cause side
the background is averaged with weight P(current state | background), exactly as PyPhi does.

`return_details=True` returns a dict. For φ_s it has `phi`, the system cause and effect states, the minimum
information partition (`mip_parts`, `mip_directions`, `mip_text`) and `number_of_cuts`. For Φ it has
`big_phi`, `phi_s`, `sum_distinctions_phi`, `sum_relations_phi`, `number_of_distinctions` and every
distinction (mechanism, cause and effect purviews with their states and φ).

The same functions work on any TPM, without an Integrat

```python
from pyintegrats import phi

phi.small_phi(state_by_node_tpm, state, connectivity_matrix)     # like pyphi.new_big_phi.sia
phi.big_phi(state_by_node_tpm, state, connectivity_matrix)       # like pyphi.new_big_phi.phi_structure
```

The TPM is state-by-node with little-endian rows and `connectivity_matrix[i][j] = 1` means that node i
influences node j, the same conventions as in PyPhi.

### Precision

| `precision` | when to use |
|---|---|
| `"float64"` (default) | matches PyPhi to 1e-8, use it for numbers you publish |
| `"float32"` | much faster on consumer GPUs. φ_s agrees to about 1e-6, Φ can pick a different purview at near ties |
| `"bfloat16"` | fastest but coarse (0.999 rounds to 1), not recommended for ring-initialized cores |

### Approximations of φ_s

The exact φ_s searches every system partition, and their number grows faster than exponentially.
`partition_scheme` restricts the search.

| `partition_scheme` | cuts searched | cuts at 6 nodes | cuts at 10 nodes |
|---|---|---|---|
| `"all"` (exact, default) | every set partition, as PyPhi | 12 348 | 48 718 566 |
| `"bipartitions"` | partitions into two parts | 279 | 4 599 |
| `"queyranne"` | Queyranne's algorithm ([Kitazono et al., 2018](https://doi.org/10.3390/e20030173)) | 585 | 2 889 |
| `"cut_one"` | one node against the rest | 54 | 90 |
| `"spectral"` | cuts along the Fiedler vector of the influence graph | 45 | 81 |

On 60 random and ring-like 4-node networks `"bipartitions"` gave the exact value in 55 cases, `"queyranne"`
in 53, `"cut_one"` and `"spectral"` in 38. IIT 4.0 normalises φ by the number of cut connections, so the
minimum information partition often has more than two parts, and every approximation can miss it. Measure
the error on your own networks against `"all"` at a size where `"all"` is still feasible.

### A note on the size of Φ

Φ is the sum of φ over distinctions *and* relations, and a relation exists for every set of two or more
distinctions that share a unit (a node in a state). The number of relations grows like 2 to the power of the
number of distinctions. A 4-node core with all 15 distinctions can have Φ ≈ 120 while it has Φ ≈ 3 to 8 in
other states, and a 6-node core with up to 63 distinctions can reach Φ ≈ 10¹⁵. PyPhi gives the same numbers,
this is how IIT 4.0 counts relations. To compare structures, the number of distinctions, the sum of
distinction φ and the logarithm of the sum of relation φ are often more readable than Φ itself.

## Verification

The test suite (`pytest`) compares φ_s, Φ and the number of distinctions with PyPhi's `feature/iit-4.0`
branch on random 3 and 4 node networks (with and without missing connections) and on every subsystem of
ring, random and Heaviside Integrats in every reachable state, including single nodes, disconnected
subsystems and networks with many ties. All of them agree to 1e-8. The PyPhi tests are skipped when PyPhi is
not installed.

```bash
pip install -e ".[test]"
pytest
```

## Examples

* [`examples/one_back.py`](examples/one_back.py) is the smallest example. It trains a 4-node core to repeat
  the previous bit and measures φ_s and Φ.
* [`examples/tct_all_subsystems.py`](examples/tct_all_subsystems.py) trains a core with temporal consistency
  training (the answer must be held over silent ticks without input) and measures φ_s and Φ of every
  subsystem in every state, with timings.
* [`studies/01_learning_means_falling_apart`](studies/01_learning_means_falling_apart) repeats the whole first
  study (840 integrats, 7 tasks) with PyIntegrats.

## Related work

PyIntegrats grew out of the study *Does learning mean falling apart? The behaviour of φ_s and Φ under
gradient descent training*
([code and paper](https://github.com/b0gd5n/does_learning_mean_falling_apart_bohdan_karpenko)).

The φ computations follow PyPhi (Mayner et al., 2018, *PLOS Computational Biology* 14(7): e1006343) and
IIT 4.0 (Albantakis et al., 2023, *PLOS Computational Biology* 19(10): e1011465). The trivial reducibility
check (`block_cm`, `block_reducible`) is ported from PyPhi.

## License

GPL-3.0-or-later, see [LICENSE](LICENSE).
