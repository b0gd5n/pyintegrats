"""Cross-checks of φ_s and Φ against PyPhi (IIT 4.0) on small networks.

PyPhi with IIT 4.0 is not on PyPI, install it from the ``feature/iit-4.0`` branch:
    pip install "git+https://github.com/wmayner/pyphi@feature/iit-4.0"
Without it these tests are skipped.
"""

import itertools

import numpy
import pytest
import torch

import pyintegrats
from pyintegrats import Integrat, phi

pyphi = pytest.importorskip("pyphi")
if not hasattr(pyphi, "new_big_phi"):
    pytest.skip("needs PyPhi with IIT 4.0 (feature/iit-4.0 branch)", allow_module_level=True)

pyphi.config.PROGRESS_BARS = False
pyphi.config.PARALLEL = False
pyphi.config.SHORTCIRCUIT_SIA = False

TOLERANCE = 1e-8


def random_network(number_of_nodes, seed, masked):
    generator = numpy.random.default_rng(seed)
    state_by_node_tpm = generator.random((2 ** number_of_nodes, number_of_nodes))
    state = tuple(generator.integers(0, 2, number_of_nodes).tolist())
    connectivity_matrix = numpy.ones((number_of_nodes, number_of_nodes), dtype=int)
    if masked:
        connectivity_matrix = (generator.random((number_of_nodes, number_of_nodes)) < 0.6).astype(int)
        for node in range(number_of_nodes):
            connectivity_matrix[node - 1][node] = 1
    return state_by_node_tpm, state, connectivity_matrix


@pytest.mark.parametrize("number_of_nodes", [3, 4])
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("masked", [False, True])
def test_whole_system_matches_pyphi(number_of_nodes, seed, masked):
    state_by_node_tpm, state, connectivity_matrix = random_network(number_of_nodes, seed, masked)
    reference = pyphi.new_big_phi.phi_structure(
        pyphi.Subsystem(pyphi.Network(state_by_node_tpm, cm=connectivity_matrix), state))
    result = phi.big_phi(state_by_node_tpm, state, connectivity_matrix, device="cpu")

    # PyPhi can report a negative φ_s for reducible systems, PyIntegrats reports 0 there.
    assert abs(max(float(reference.sia.phi), 0.0) - result["phi_s"]) < TOLERANCE
    assert abs(reference.big_phi - result["big_phi"]) < TOLERANCE
    assert len(reference.distinctions) == result["number_of_distinctions"]


@pytest.mark.parametrize("initialization", ["probabilistic_sigmoid_ring", "random", "heaviside_ring"])
def test_every_subsystem_of_an_integrat_matches_pyphi(initialization):
    torch.manual_seed(0)
    activation = "heaviside" if initialization == "heaviside_ring" else "probabilistic_sigmoid"
    core = Integrat(4, activation=activation, initialization=initialization, enabled_weights_percent=70, seed=1)
    with torch.no_grad():
        core.core_weights.add_(torch.randn(4, 4) * 2 * core.connection_mask)
    background_inputs = torch.randn(4) * 0.5

    checked = 0
    for state_index in range(16):
        core_state = []
        for node in range(4):
            core_state.append((state_index >> node) & 1)
        for size in range(1, 5):
            for subsystem_nodes in itertools.combinations(range(4), size):
                if not core.is_state_reachable(core_state, background_inputs, subsystem_nodes):
                    continue
                reference = core.get_big_phi_pyphi(core_state, background_inputs, subsystem_nodes)
                result = core.get_big_phi(core_state, background_inputs, return_details=True,
                                          subsystem_nodes=subsystem_nodes)
                small_phi = core.get_small_phi(core_state, background_inputs, subsystem_nodes=subsystem_nodes)
                assert abs(max(float(reference.sia.phi), 0.0) - small_phi) < TOLERANCE
                assert abs(reference.big_phi - result["big_phi"]) < TOLERANCE * max(1.0, reference.big_phi)
                checked += 1
    assert checked > 0


def test_version():
    assert isinstance(pyintegrats.__version__, str)
