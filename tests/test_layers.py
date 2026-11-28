"""Tests of the layers and of the φ options that do not need PyPhi."""

import itertools

import pytest
import torch

from pyintegrats import Activation, Delay, Dense, Integrat, Population, phi


def test_sequential_shapes_and_gradients():
    model = torch.nn.Sequential(Dense(2, 5), Integrat(5, seed=0), Activation("sigmoid"), Dense(5, 3),
                                Activation("softmax"))
    outputs = model(torch.rand(4, 7, 2))
    assert outputs.shape == (4, 7, 3)
    outputs.sum().backward()
    assert model[1].core_weights.grad is not None
    assert model[1].last_states.shape == (4, 7, 5)


def test_core_states_are_binary():
    for activation in ("heaviside", "probabilistic_sigmoid"):
        core = Integrat(4, activation=activation, initialization="random", seed=0)
        core(torch.randn(3, 5, 4))
        assert bool(((core.last_states == 0) | (core.last_states == 1)).all())


def test_disabled_connections_stay_zero_and_untrained():
    core = Integrat(6, initialization="random", enabled_weights_percent=30, seed=0)
    core(torch.randn(2, 4, 6)).sum().backward()
    assert bool((core.core_weights.grad[core.connection_mask == 0] == 0).all())
    assert bool(core.get_connectivity_matrix().equal((core.connection_mask.T > 0).to(torch.int64)))


def test_heaviside_ring_copies_the_neighbour():
    core = Integrat(5, activation="heaviside", initialization="heaviside_ring", seed=0)
    first_state = torch.tensor([[1.0, 0.0, 1.0, 1.0, 0.0]])
    core(torch.zeros(1, 1, 5), initial_state=first_state)
    assert core.last_states[0, 0].tolist() == torch.roll(first_state[0], 1).tolist()


def test_unknown_names_raise():
    with pytest.raises(ValueError):
        Integrat(3, activation="tanh")
    with pytest.raises(ValueError):
        Integrat(3, initialization="nope")
    with pytest.raises(ValueError):
        Activation("nope")
    with pytest.raises(ValueError):
        phi.small_phi(torch.rand(8, 3), (0, 1, 0), partition_scheme="nope", device="cpu")


def test_approximate_schemes_keep_the_system_states_and_search_fewer_cuts():
    torch.manual_seed(0)
    for seed in range(10):
        generator = torch.Generator().manual_seed(seed)
        state_by_node_tpm = torch.rand((16, 4), generator=generator, dtype=torch.float64)
        exact = phi.small_phi(state_by_node_tpm, (1, 0, 1, 0), device="cpu", stop_when_no_information=False)
        for partition_scheme in phi.PARTITION_SCHEMES:
            approximate = phi.small_phi(state_by_node_tpm, (1, 0, 1, 0), device="cpu",
                                        partition_scheme=partition_scheme, stop_when_no_information=False)
            assert approximate["cause_state"] == exact["cause_state"]
            assert approximate["effect_state"] == exact["effect_state"]
            assert approximate["number_of_cuts"] <= exact["number_of_cuts"] or partition_scheme == "queyranne"


def test_float32_is_close_to_float64():
    core = Integrat(4, initialization="random", seed=3)
    for state_index in range(16):
        core_state = []
        for node in range(4):
            core_state.append((state_index >> node) & 1)
        exact = core.get_small_phi(core_state)
        fast = core.get_small_phi(core_state, precision="float32")
        assert abs(exact - fast) < 1e-4


def test_subsystem_tables():
    core = Integrat(4, initialization="random", seed=0)
    for subsystem_nodes in itertools.combinations(range(4), 2):
        tpm = core.get_transition_probability_matrix(None, subsystem_nodes, [1, 0, 1, 0])
        cause_tpm = core.get_cause_transition_probability_matrix(None, subsystem_nodes, [1, 0, 1, 0])
        assert tpm.shape == (4, 2)
        assert cause_tpm.shape == (4, 2)
        assert bool(((cause_tpm >= 0) & (cause_tpm <= 1)).all())


def test_delay_shifts_by_one_tick():
    values = torch.arange(6, dtype=torch.float32).reshape(1, 3, 2)
    shifted = Delay(1)(values)
    assert shifted[0, 0].tolist() == [0.0, 0.0]
    assert shifted[0, 1:].tolist() == values[0, :2].tolist()


def test_no_self_loops():
    core = Integrat(4, initialization="random", self_loops=False, seed=0)
    assert float(core.connection_mask.diagonal().abs().sum()) == 0.0
    assert float(core.core_weights.diagonal().abs().sum()) == 0.0


def test_population_matches_its_members():
    models = []
    for seed in range(3):
        models.append(torch.nn.Sequential(Dense(2, 4), Integrat(4, initialization="random", use_probabilities=True,
                                                                seed=seed), Activation("sigmoid"), Delay(1),
                                          Dense(4, 1)))
    population = Population(models)
    inputs = torch.rand(3, 5, 6, 2)
    outputs = population(inputs)
    assert outputs.shape == (3, 5, 6, 1)
    for member_index in range(3):
        assert torch.allclose(outputs[member_index], population.member(member_index)(inputs[member_index]), atol=1e-6)

    optimizer = torch.optim.AdamW(population.parameters(), lr=0.1)
    population(inputs).sum().backward()
    optimizer.step()
    for member_index in range(3):
        assert torch.allclose(population(inputs)[member_index],
                              population.member(member_index)(inputs[member_index]), atol=1e-6)
