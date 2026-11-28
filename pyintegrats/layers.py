"""Layers of PyIntegrats. They are ordinary ``torch.nn.Module`` objects and stack with ``torch.nn.Sequential``::

    model = torch.nn.Sequential(
        Dense(4, 8),
        Integrat(8, activation="probabilistic_sigmoid", initialization="probabilistic_sigmoid_ring"),
        Activation("sigmoid"),
        Dense(8, 2),
        Activation("sigmoid"))

Data has the shape ``(batch, time, features)``. The ``Dense`` layer before an ``Integrat`` acts as the input
weights of the core, and its output is added to the core's sum on every tick. The ``Integrat`` returns the sums
z of its nodes, and the ``Activation`` after it turns them into what the next layer reads (for example
``sigmoid`` reads the core's probabilities instead of its samples). Inside the core the nodes are always 0 or 1,
so the core can be measured with PyPhi and with :mod:`pyintegrats.phi`.
"""

import math

import torch

from pyintegrats import phi
from pyintegrats.activations import CORE_ACTIVATION_NAMES, apply_activation


INITIALIZATIONS = ["random", "heaviside_ring", "probabilistic_sigmoid_ring"]


class Dense(torch.nn.Linear):
    """A fully connected layer. It works on the last axis, so ``(batch, time, features)`` is fine as it is."""


class Activation(torch.nn.Module):
    """An activation as a layer, see :func:`pyintegrats.activations.apply_activation`."""

    def __init__(self, activation_name):
        super().__init__()
        apply_activation(torch.zeros(1), activation_name)
        self.activation_name = activation_name

    def forward(self, values):
        return apply_activation(values, self.activation_name)

    def extra_repr(self):
        return self.activation_name


class Delay(torch.nn.Module):
    """Shift a sequence ``(batch, time, features)`` by ``ticks`` along time, filling the start with zeros.

    ``Integrat, Activation("sigmoid"), Delay(1), Dense`` makes the readout see the core of the previous tick,
    as in the original Integrat, where the output nodes read the core before it updates.
    """

    def __init__(self, ticks=1):
        super().__init__()
        self.ticks = ticks

    def forward(self, values):
        if self.ticks == 0:
            return values
        return torch.cat([torch.zeros_like(values[:, :self.ticks]), values[:, :-self.ticks]], dim=1)

    def extra_repr(self):
        return "ticks=" + str(self.ticks)


class Integrat(torch.nn.Module):
    """The recurrent core of an integrat.

    On every tick the nodes listen to the core at the previous tick and to the previous layer at this tick::

        z(t) = W s(t-1) + b + x(t)
        s(t) = activation(z(t))        (0 or 1)

    ``forward`` returns z for every tick with shape ``(batch, time, core_nodes_quantity)``. The states s are kept
    in ``last_states`` (without gradients) for measuring φ.

    Args:
        core_nodes_quantity: number of core nodes.
        activation: ``"heaviside"`` or ``"probabilistic_sigmoid"``.
        initialization: ``"random"``, ``"heaviside_ring"`` or ``"probabilistic_sigmoid_ring"``.
        enabled_weights_percent: percentage of core connections that exist. The others stay 0 forever and
            are not trained. 100 means all to all. Ring connections are always enabled by ring initializations.
        self_loops: whether a node may listen to itself. Without self loops the diagonal stays 0.
        ring_probability: for ``"probabilistic_sigmoid_ring"``, the probability that a node copies its ring
            neighbour.
        use_probabilities: nodes pass ``sigmoid(z)`` to each other instead of samples (a deterministic RNN).
        seed: seed of the initialization.
    """

    def __init__(self, core_nodes_quantity, activation="probabilistic_sigmoid",
                 initialization="probabilistic_sigmoid_ring", enabled_weights_percent=100,
                 ring_probability=0.999, use_probabilities=False, self_loops=True, seed=None):
        super().__init__()
        if activation not in CORE_ACTIVATION_NAMES:
            raise ValueError("The activation of an Integrat core must be one of " + str(CORE_ACTIVATION_NAMES))

        self.core_nodes_quantity = core_nodes_quantity
        self.activation = activation
        self.use_probabilities = use_probabilities
        self.self_loops = self_loops

        self.core_weights = torch.nn.Parameter(torch.zeros(core_nodes_quantity, core_nodes_quantity))
        self.core_biases = torch.nn.Parameter(torch.zeros(core_nodes_quantity))
        self.register_buffer("connection_mask", torch.ones(core_nodes_quantity, core_nodes_quantity))

        self.last_states = None

        self.initialise(initialization, enabled_weights_percent, ring_probability, seed)

    @torch.no_grad()
    def initialise(self, initialization="probabilistic_sigmoid_ring", enabled_weights_percent=100,
                   ring_probability=0.999, seed=None):
        """(Re)initialise the core weights, biases and connection mask."""
        generator = torch.Generator()
        if seed is None:
            generator.seed()
        else:
            generator.manual_seed(seed)

        # connection_mask[k][j] = 1 means the connection from node j to node k exists.
        connection_mask = (torch.rand(self.core_nodes_quantity, self.core_nodes_quantity, generator=generator) * 100
                           < enabled_weights_percent).to(torch.float32)
        core_weights = torch.zeros(self.core_nodes_quantity, self.core_nodes_quantity)
        core_biases = torch.zeros(self.core_nodes_quantity)

        if initialization == "random":
            core_weights = (torch.rand(self.core_nodes_quantity, self.core_nodes_quantity, generator=generator)
                            - 0.5) * connection_mask

        elif initialization == "heaviside_ring" or initialization == "probabilistic_sigmoid_ring":
            if initialization == "heaviside_ring":
                # A neighbour at 1 gives z = 0.5 > 0, a neighbour at 0 gives z = -0.5, so the node copies it exactly.
                ring_gain = 1.0
            else:
                # A neighbour at 1 gives sigmoid(gain / 2) = ring_probability, at 0 it gives 1 - ring_probability.
                ring_gain = 2 * math.log(ring_probability / (1 - ring_probability))
            for node in range(self.core_nodes_quantity):
                core_weights[node][node - 1] = ring_gain
                connection_mask[node][node - 1] = 1
            core_biases.fill_(-ring_gain / 2)

        else:
            raise ValueError("Unknown initialization " + str(initialization) + ", available " + str(INITIALIZATIONS))

        if not self.self_loops:
            connection_mask.fill_diagonal_(0)
            core_weights = core_weights * connection_mask

        self.core_weights.copy_(core_weights)
        self.core_biases.copy_(core_biases)
        self.connection_mask.copy_(connection_mask)

    def forward(self, inputs, initial_state=None):
        if initial_state is None:
            state = torch.zeros(inputs.shape[0], self.core_nodes_quantity, device=inputs.device, dtype=inputs.dtype)
        else:
            state = initial_state

        # Disabled connections are multiplied by 0, so they have no effect and get no gradient.
        effective_weights = self.core_weights * self.connection_mask

        summands = []
        states = []
        for time_step in range(inputs.shape[1]):
            summand = state @ effective_weights.T + self.core_biases + inputs[:, time_step, :]
            if self.use_probabilities and self.activation == "probabilistic_sigmoid":
                state = torch.sigmoid(summand)
            else:
                state = apply_activation(summand, self.activation)
            summands.append(summand)
            states.append(state)

        self.last_states = torch.stack(states, dim=1).detach()
        return torch.stack(summands, dim=1)

    def extra_repr(self):
        return ("core_nodes_quantity=" + str(self.core_nodes_quantity) + ", activation=" + self.activation
                + ", enabled_connections=" + str(int(self.connection_mask.sum())) + "/"
                + str(self.core_nodes_quantity ** 2))

    # ---------------------------------------------------------------- transition probabilities

    def binary_core_state(self, core_state, subsystem_nodes=None):
        """The core state (or its subsystem part) as a tuple of 0 and 1."""
        binary_state = []
        for node in range(len(core_state)):
            if subsystem_nodes is not None and node not in subsystem_nodes:
                continue
            if float(core_state[node]) > 0.5:
                binary_state.append(1)
            else:
                binary_state.append(0)
        return tuple(binary_state)

    @torch.no_grad()
    def get_transition_probability_matrix(self, background_inputs=None, subsystem_nodes=None, core_state=None):
        """State-by-node TPM of the core (float64, on the CPU), little-endian rows as in PyPhi.

        ``background_inputs`` is the x that the previous layer would send (for example the output of the
        ``Dense`` layer on a silent tick). It is held constant. With ``subsystem_nodes`` the other core nodes
        are fixed in their state from ``core_state``, as PyPhi does on the effect side, and only the rows and
        columns of the subsystem remain.
        """
        all_states = ((torch.arange(2 ** self.core_nodes_quantity, device=self.core_weights.device)[:, None]
                       >> torch.arange(self.core_nodes_quantity, device=self.core_weights.device)) & 1
                      ).to(self.core_weights.dtype)
        summands = all_states @ (self.core_weights * self.connection_mask).T + self.core_biases
        if background_inputs is not None:
            summands = summands + torch.as_tensor(background_inputs, dtype=summands.dtype, device=summands.device)

        if self.activation == "heaviside":
            transition_probability_matrix = (summands > 0).to(torch.float64).cpu()
        else:
            transition_probability_matrix = torch.sigmoid(summands).to(torch.float64).cpu()

        if subsystem_nodes is None:
            return transition_probability_matrix

        binary_state = self.binary_core_state(core_state)
        external_row = 0
        for node in range(self.core_nodes_quantity):
            if node not in subsystem_nodes:
                external_row += binary_state[node] << node
        rows = []
        for subsystem_state_index in range(2 ** len(subsystem_nodes)):
            row = external_row
            for position in range(len(subsystem_nodes)):
                row += ((subsystem_state_index >> position) & 1) << subsystem_nodes[position]
            rows.append(row)
        return transition_probability_matrix[rows][:, list(subsystem_nodes)]

    @torch.no_grad()
    def get_cause_transition_probability_matrix(self, background_inputs=None, subsystem_nodes=None, core_state=None):
        """TPM of the cause side, like ``backward_tpm`` in PyPhi. For the whole core it equals the usual TPM.

        For a subsystem the background in the past is not fixed but averaged out with weight
        P(current core state | background). Returns ``None`` if the current core state is unreachable.
        """
        transition_probability_matrix = self.get_transition_probability_matrix(background_inputs)
        if subsystem_nodes is None:
            return transition_probability_matrix

        binary_state = torch.tensor(self.binary_core_state(core_state), dtype=torch.float64)
        current_state_probabilities = torch.where(binary_state[None, :] == 1, transition_probability_matrix,
                                                  1.0 - transition_probability_matrix).prod(dim=1)
        if float(current_state_probabilities.sum()) == 0.0:
            return None

        external_nodes = []
        for node in range(self.core_nodes_quantity):
            if node not in subsystem_nodes:
                external_nodes.append(node)

        cause_transition_probability_matrix = torch.zeros((2 ** len(subsystem_nodes), len(subsystem_nodes)),
                                                          dtype=torch.float64)
        for external_state_index in range(2 ** len(external_nodes)):
            external_row = 0
            for position in range(len(external_nodes)):
                external_row += ((external_state_index >> position) & 1) << external_nodes[position]
            rows = []
            for subsystem_state_index in range(2 ** len(subsystem_nodes)):
                row = external_row
                for position in range(len(subsystem_nodes)):
                    row += ((subsystem_state_index >> position) & 1) << subsystem_nodes[position]
                rows.append(row)
            weight = current_state_probabilities[rows].sum() / current_state_probabilities.sum()
            cause_transition_probability_matrix += (
                weight * transition_probability_matrix[rows][:, list(subsystem_nodes)])
        return cause_transition_probability_matrix

    def get_connectivity_matrix(self, subsystem_nodes=None):
        """Connectivity matrix of the core, ``[i][j] = 1`` if node i influences node j (the mask transposed)."""
        connectivity_matrix = (self.connection_mask.T > 0).to(torch.int64).cpu()
        if subsystem_nodes is None:
            return connectivity_matrix
        return connectivity_matrix[list(subsystem_nodes)][:, list(subsystem_nodes)]

    def is_state_reachable(self, core_state, background_inputs=None, subsystem_nodes=None):
        """Whether the core (or the subsystem) can get into this state in one tick from some state.

        For a subsystem, as in PyPhi, the whole core state must be reachable (for the cause side) and the
        subsystem state must be reachable with the other core nodes fixed in their current state.
        """
        transition_probability_matrix = self.get_transition_probability_matrix(background_inputs)
        binary_state = torch.tensor(self.binary_core_state(core_state), dtype=torch.float64)
        core_reachable = float(torch.where(binary_state[None, :] == 1, transition_probability_matrix,
                                           1.0 - transition_probability_matrix).prod(dim=1).sum()) > 0.0
        if subsystem_nodes is None or not core_reachable:
            return core_reachable

        transition_probability_matrix = self.get_transition_probability_matrix(background_inputs, subsystem_nodes,
                                                                              core_state)
        binary_state = torch.tensor(self.binary_core_state(core_state, subsystem_nodes), dtype=torch.float64)
        return float(torch.where(binary_state[None, :] == 1, transition_probability_matrix,
                                 1.0 - transition_probability_matrix).prod(dim=1).sum()) > 0.0

    # ---------------------------------------------------------------- integrated information

    def get_small_phi(self, core_state, background_inputs=None, return_details=False, precision="float64",
                      subsystem_nodes=None, partition_scheme="all", device=None):
        """φ_s of the core (or of a subsystem), as ``pyphi.new_big_phi.sia(...).phi``.

        See :func:`pyintegrats.phi.small_phi` for ``precision``, ``partition_scheme`` and ``device``
        (for very small cores ``"cpu"`` can be faster than the GPU).
        ``return_details=True`` returns the whole result dict instead of the number.
        """
        result = phi.small_phi(
            self.get_transition_probability_matrix(background_inputs, subsystem_nodes, core_state),
            self.binary_core_state(core_state, subsystem_nodes),
            self.get_connectivity_matrix(subsystem_nodes),
            cause_state_by_node_tpm=self.get_cause_transition_probability_matrix(background_inputs, subsystem_nodes,
                                                                                core_state),
            precision=precision,
            partition_scheme=partition_scheme,
            device=device,
            stop_when_no_information=False)
        if return_details:
            return result
        return result["phi"]

    def get_big_phi(self, core_state, background_inputs=None, return_details=False, precision="float64",
                    subsystem_nodes=None, device=None):
        """Φ of the core (or of a subsystem), as ``pyphi.new_big_phi.phi_structure(...).big_phi``.

        ``return_details=True`` returns the whole Φ-structure dict (φ_s, distinctions, sums) instead of Φ.
        """
        result = phi.big_phi(
            self.get_transition_probability_matrix(background_inputs, subsystem_nodes, core_state),
            self.binary_core_state(core_state, subsystem_nodes),
            self.get_connectivity_matrix(subsystem_nodes),
            cause_state_by_node_tpm=self.get_cause_transition_probability_matrix(background_inputs, subsystem_nodes,
                                                                                core_state),
            precision=precision,
            device=device,
            node_indices=subsystem_nodes,
            network_connectivity_matrix=self.get_connectivity_matrix())
        if return_details:
            return result
        return result["big_phi"]

    # ---------------------------------------------------------------- PyPhi (optional, for cross-checking)

    def get_core_subsystem_pyphi(self, core_state, background_inputs=None, subsystem_nodes=None):
        """The core as a ``pyphi.Subsystem``. Needs PyPhi with IIT 4.0 (the ``feature/iit-4.0`` branch)."""
        import pyphi
        pyphi.config.PROGRESS_BARS = False
        pyphi.config.PARALLEL = False
        pyphi.config.SHORTCIRCUIT_SIA = False
        network = pyphi.Network(self.get_transition_probability_matrix(background_inputs).numpy(),
                                cm=self.get_connectivity_matrix().numpy())
        if subsystem_nodes is None:
            return pyphi.Subsystem(network, self.binary_core_state(core_state))
        return pyphi.Subsystem(network, self.binary_core_state(core_state), nodes=tuple(subsystem_nodes))

    def get_small_phi_pyphi(self, core_state, background_inputs=None, subsystem_nodes=None):
        """φ_s through PyPhi, slow, for cross-checking."""
        import pyphi
        return pyphi.new_big_phi.sia(self.get_core_subsystem_pyphi(core_state, background_inputs, subsystem_nodes)).phi

    def get_big_phi_pyphi(self, core_state, background_inputs=None, subsystem_nodes=None):
        """The Φ-structure through PyPhi, slow, for cross-checking."""
        import pyphi
        return pyphi.new_big_phi.phi_structure(
            self.get_core_subsystem_pyphi(core_state, background_inputs, subsystem_nodes))
