"""Structure integrated information Φ (IIT 4.0) on the GPU, matching ``pyphi.new_big_phi.phi_structure``.

Steps (the same as PyPhi):

1. φ_s of the system and its cause and effect states (:func:`pyintegrats.phi.small_phi`).
2. φ of every mechanism over every purview in every purview state, in batches of equally sized
   (mechanism, purview) pairs. This is the heavy part.
3. Distinctions. For every mechanism the best cause and effect purviews (maximum φ, with ties) are chosen,
   and among the ties the first one congruent with the system state is taken, in PyPhi's order.
   Without a congruent candidate there is no distinction. Distinction φ = min(cause φ, effect φ).
4. Relations. A unit is a pair (node, state). The sum of φ over all relations is computed analytically,
   like ``AnalyticalRelations`` in PyPhi, which gives the same value as enumerating every relation.
5. Φ = sum of distinction φ + sum of relation φ.
"""

import torch

from pyintegrats.phi._common import (TOLERANCES, all_subsets, bits_table, marginalize_by_connectivity,
                                     precision_to_dtype, resolve_device, subset_products, ternary_table)
from pyintegrats.phi.connectivity import purviews_in_pyphi_order
from pyintegrats.phi.partitions import mechanism_partition_index
from pyintegrats.phi.small_phi import small_phi


# Largest number of elements in the biggest intermediate array.
ELEMENTS_LIMIT = 2 ** 25


def phis_for_pairs(ternary, network_state, direction, mechanism_array, purview_array, tolerance):
    """φ of a batch of (mechanism, purview) pairs with mechanisms of size a and purviews of size b.

    ``mechanism_array`` has shape ``(Q, a)`` and ``purview_array`` shape ``(Q, b)``, both node indexes.
    Returns ``state_phi[pair, purview_state]`` (0 when reducible), ``is_maximal[pair, purview_state]``
    (maximum intrinsic information) and ``reachable[pair]`` (on the cause side, whether the current
    mechanism state can be reached at all).
    """
    device = ternary.device
    mechanism_size = mechanism_array.shape[1]
    purview_size = purview_array.shape[1]
    mechanism_current_state = network_state[mechanism_array]
    mechanism_mask_bits = bits_table(mechanism_size, device)
    purview_state_bits = bits_table(purview_size, device)

    if direction == "effect":
        rows = (mechanism_mask_bits[None] * (1 + mechanism_current_state)[:, None, :]
                * (3 ** mechanism_array)[:, None, :]).sum(-1)
        probabilities_on = torch.take_along_dim(ternary[rows], purview_array[:, None, :], dim=2)
        node_probabilities = torch.where(purview_state_bits[None, :, None, :] == 1,
                                         probabilities_on[:, None], 1.0 - probabilities_on[:, None])
        table = subset_products(node_probabilities).reshape(len(purview_array), 2 ** purview_size, -1)

        unconstrained_rows = ((1 + mechanism_mask_bits)[None] * (3 ** mechanism_array)[:, None, :]).sum(-1)
        unconstrained_on = torch.take_along_dim(ternary[unconstrained_rows], purview_array[:, None, :], dim=2)
        unconstrained = torch.where(purview_state_bits[None, None, :, :] == 1,
                                    unconstrained_on[:, :, None, :], 1.0 - unconstrained_on[:, :, None, :]
                                    ).prod(dim=-1).mean(dim=1)
        forward = table[:, :, -1]
        selectivity = forward
    else:
        rows = (purview_state_bits[None, None, :, :] * (1 + purview_state_bits)[None, :, None, :]
                * (3 ** purview_array)[:, None, None, :]).sum(-1)
        probabilities_on = torch.take_along_dim(ternary[rows], mechanism_array[:, None, None, :], dim=3)
        node_probabilities = torch.where(mechanism_current_state[:, None, None, :] == 1,
                                         probabilities_on, 1.0 - probabilities_on)
        table = subset_products(node_probabilities).permute(0, 1, 3, 2).reshape(
            len(purview_array), 2 ** purview_size, -1)
        forward = table[:, :, -1]
        selectivity = forward / forward.sum(dim=1, keepdim=True)
        unconstrained = forward.mean(dim=1, keepdim=True)

    intrinsic = selectivity * torch.nan_to_num(torch.log2(forward / unconstrained), nan=0.0)
    is_maximal = torch.abs(intrinsic - intrinsic.max(dim=1, keepdim=True).values) < tolerance

    parts_index, connections_divisor = mechanism_partition_index(mechanism_size, purview_size, device, ternary.dtype)

    states_per_chunk = max(1, ELEMENTS_LIMIT // (len(purview_array) * parts_index.shape[0]))
    state_phi_chunks = []
    for state_start in range(0, 2 ** purview_size, states_per_chunk):
        state_end = min(state_start + states_per_chunk, 2 ** purview_size)
        partitioned = torch.ones((len(purview_array), state_end - state_start, parts_index.shape[0]),
                                 dtype=ternary.dtype, device=device)
        for part_column in range(parts_index.shape[1]):
            partitioned = partitioned * table[:, state_start:state_end, parts_index[:, part_column]]

        phi = selectivity[:, state_start:state_end, None] * torch.nan_to_num(
            torch.log2(forward[:, state_start:state_end, None] / partitioned), nan=0.0)
        del partitioned
        normalized_phi = phi / connections_divisor
        # The MIP is the minimum normalised φ, ties go to the larger φ.
        state_phi = torch.where(
            torch.abs(normalized_phi - normalized_phi.min(dim=2, keepdim=True).values) <= tolerance,
            phi, float("-inf")).max(dim=2).values
        del normalized_phi
        state_phi_chunks.append(torch.where((phi <= tolerance).any(dim=2), 0.0, state_phi))
        del phi

    if direction == "cause":
        reachable = forward.sum(dim=1) > 0
    else:
        reachable = torch.ones(len(purview_array), dtype=torch.bool, device=device)
    return torch.cat(state_phi_chunks, dim=1), is_maximal, reachable


def mechanism_purview_tables(ternary, network_state, direction, number_of_nodes, system_state_indices, tolerance):
    """Tables over every mechanism m and every purview p (indexes into ``all_subsets``), on the device.

    ``purview_phi[m, p]`` is φ of the best purview state (as ``find_mip`` in PyPhi),
    ``first_state[m, p]`` is the first of the tied best states, and ``tie_congruent[m, p]`` tells whether
    one of the tied states matches the system state.
    """
    device = ternary.device
    subsets = all_subsets(number_of_nodes)
    purview_phi = torch.zeros((len(subsets), len(subsets)), dtype=ternary.dtype, device=device)
    first_state = torch.zeros((len(subsets), len(subsets)), dtype=torch.int64, device=device)
    tie_congruent = torch.zeros((len(subsets), len(subsets)), dtype=torch.bool, device=device)

    for mechanism_size in range(1, number_of_nodes + 1):
        mechanism_indexes = []
        mechanism_nodes = []
        for subset_index in range(len(subsets)):
            if len(subsets[subset_index]) == mechanism_size:
                mechanism_indexes.append(subset_index)
                mechanism_nodes.append(subsets[subset_index])
        for purview_size in range(1, number_of_nodes + 1):
            purview_indexes = []
            purview_nodes = []
            for subset_index in range(len(subsets)):
                if len(subsets[subset_index]) == purview_size:
                    purview_indexes.append(subset_index)
                    purview_nodes.append(subsets[subset_index])

            pair_mechanism_indexes = torch.tensor(mechanism_indexes, device=device).repeat_interleave(
                len(purview_indexes))
            pair_purview_indexes = torch.tensor(purview_indexes, device=device).repeat(len(mechanism_indexes))
            pair_mechanism_array = torch.tensor(mechanism_nodes, device=device).repeat_interleave(
                len(purview_indexes), dim=0)
            pair_purview_array = torch.tensor(purview_nodes, device=device).repeat(len(mechanism_indexes), 1)

            parts_index, connections_divisor = mechanism_partition_index(mechanism_size, purview_size, device,
                                                                         ternary.dtype)
            pairs_per_chunk = max(1, ELEMENTS_LIMIT // ((2 ** purview_size) * parts_index.shape[0]))
            for pair_start in range(0, len(pair_mechanism_indexes), pairs_per_chunk):
                pair_end = min(pair_start + pairs_per_chunk, len(pair_mechanism_indexes))
                state_phi, is_maximal, reachable = phis_for_pairs(
                    ternary, network_state, direction, pair_mechanism_array[pair_start:pair_end],
                    pair_purview_array[pair_start:pair_end], tolerance)

                maximal_phi = torch.where(is_maximal, state_phi, float("-inf")).max(dim=1).values
                ties = is_maximal & (torch.abs(state_phi - maximal_phi[:, None]) <= tolerance)
                system_state_index = system_state_indices[pair_purview_indexes[pair_start:pair_end]]
                # An unreachable mechanism state gives φ = 0, and its only "tie" is state 0.
                rows = pair_mechanism_indexes[pair_start:pair_end]
                columns = pair_purview_indexes[pair_start:pair_end]
                purview_phi[rows, columns] = torch.where(reachable, maximal_phi, 0.0)
                first_state[rows, columns] = torch.where(reachable, torch.argmax(ties.to(torch.int64), dim=1), 0)
                tie_congruent[rows, columns] = torch.where(
                    reachable, torch.gather(ties, 1, system_state_index[:, None])[:, 0], system_state_index == 0)
    return purview_phi, first_state, tie_congruent


def maximally_irreducible(purview_phi, first_state, tie_congruent, rank, system_state_indices, check_congruence,
                          tolerance):
    """``find_mice`` and ``resolve_congruence`` of PyPhi for every mechanism at once.

    ``rank[m, p]`` is the position of purview p in PyPhi's order for mechanism m (inf for trivially
    reducible purviews). The candidates in PyPhi's order are all tied states of the first best purview,
    then the first state of every other best purview. The first one congruent with the system state wins.
    Returns the φ, purview index, purview state index and existence of every mechanism's MICE.
    """
    valid = torch.isfinite(rank)
    best_phi = torch.clamp(torch.where(valid, purview_phi, float("-inf")).max(dim=1).values, min=0.0)
    ties = valid & (torch.abs(purview_phi - best_phi[:, None]) <= tolerance)
    first_purview = torch.argmin(torch.where(ties, rank, float("inf")), dim=1)
    mechanism_range = torch.arange(len(purview_phi), device=purview_phi.device)

    if not check_congruence:
        return best_phi, first_purview, first_state[mechanism_range, first_purview], ties.any(dim=1)

    first_purview_congruent = tie_congruent[mechanism_range, first_purview]
    congruent_rank = torch.where(ties & (first_state == system_state_indices[None, :]), rank, float("inf"))
    second_purview = torch.argmin(congruent_rank, dim=1)
    second_exists = torch.isfinite(congruent_rank.min(dim=1).values)

    chosen_purview = torch.where(first_purview_congruent, first_purview, second_purview)
    return (best_phi, chosen_purview, system_state_indices[chosen_purview],
            (first_purview_congruent | second_exists) & ties.any(dim=1))


def sum_of_relations_phi(distinctions):
    """Sum of φ over all relations, analytically.

    A relation of a set of distinctions has φ = |shared units| * min(φ_d / |units of d|). The sum over every
    set of 2 or more distinctions splits by unit. For a unit shared by k distinctions, their values
    φ_d / |units of d| are sorted and summed with weights 2**(k - 1 - i) - 1. Self relations (units shared by
    the cause and the effect of one distinction) are added separately.
    """
    values_of_unit = {}
    for distinction_index in range(len(distinctions)):
        units = list(distinctions[distinction_index]["purview_union"])
        for unit_index in range(len(units)):
            if units[unit_index] not in values_of_unit:
                values_of_unit[units[unit_index]] = []
            values_of_unit[units[unit_index]].append(
                distinctions[distinction_index]["phi"] / len(distinctions[distinction_index]["purview_union"]))

    total = 0.0
    units = list(values_of_unit.keys())
    for unit_index in range(len(units)):
        values = sorted(values_of_unit[units[unit_index]])
        for value_index in range(len(values)):
            total += values[value_index] * (2 ** (len(values) - 1 - value_index) - 1)

    for distinction_index in range(len(distinctions)):
        total += (len(distinctions[distinction_index]["cause_units"] & distinctions[distinction_index]["effect_units"])
                  * distinctions[distinction_index]["phi"] / len(distinctions[distinction_index]["purview_union"]))
    return total


@torch.no_grad()
def big_phi(state_by_node_tpm, state, connectivity_matrix=None, cause_state_by_node_tpm=None,
            precision="float64", device=None, system_cause_state=None, system_effect_state=None,
            node_indices=None, network_connectivity_matrix=None):
    """Structure integrated information Φ and the Φ-structure of a system in a state (IIT 4.0).

    Args:
        state_by_node_tpm, state, connectivity_matrix, cause_state_by_node_tpm, precision, device:
            as in :func:`pyintegrats.phi.small_phi`.
        system_cause_state, system_effect_state: the system's cause and effect states, if φ_s was already
            computed. Otherwise they come from :func:`pyintegrats.phi.small_phi`.
        node_indices, network_connectivity_matrix: when the system is a subsystem of a larger network, the
            network indexes of its nodes and the connectivity matrix of the whole network. They do not change
            any φ, only which of several equally good purviews is chosen, so that ties are resolved exactly as
            PyPhi resolves them. ``None`` means the system is the whole network.

    Returns:
        A dict with ``"big_phi"``, ``"sum_distinctions_phi"``, ``"sum_relations_phi"``,
        ``"number_of_distinctions"``, ``"phi_s"`` and ``"distinctions"``. Every distinction is a dict with
        ``"mechanism"``, ``"mechanism_state"``, ``"cause_purview"``, ``"cause_state"``, ``"cause_phi"``,
        ``"effect_purview"``, ``"effect_state"``, ``"effect_phi"``, ``"phi"`` and its units.
    """
    device = resolve_device(device)
    dtype = precision_to_dtype(precision)
    tolerance = TOLERANCES[dtype]

    state_by_node_tpm = torch.as_tensor(state_by_node_tpm, dtype=torch.float64)
    if cause_state_by_node_tpm is None:
        cause_state_by_node_tpm = state_by_node_tpm
    cause_state_by_node_tpm = torch.as_tensor(cause_state_by_node_tpm, dtype=torch.float64)
    number_of_nodes = state_by_node_tpm.shape[1]
    network_state = []
    for node in range(number_of_nodes):
        network_state.append(int(state[node]))

    system = None
    check_congruence = True
    if system_cause_state is None or system_effect_state is None:
        system = small_phi(state_by_node_tpm, network_state, connectivity_matrix,
                           cause_state_by_node_tpm=cause_state_by_node_tpm, precision=precision, device=device,
                           stop_when_no_information=False)
        system_cause_state = system["cause_state"]
        system_effect_state = system["effect_state"]
        check_congruence = system["system_state_specified"]

    result = {"big_phi": 0.0, "sum_distinctions_phi": 0.0, "sum_relations_phi": 0.0,
              "number_of_distinctions": 0, "distinctions": [], "phi_s": None}
    if system is not None:
        result["phi_s"] = system["phi"]
    if system_cause_state is None or system_effect_state is None:
        return result

    if connectivity_matrix is None:
        connectivity_matrix = torch.ones((number_of_nodes, number_of_nodes))
    connectivity_numpy = torch.as_tensor(connectivity_matrix).to(torch.int64).cpu().numpy()
    if node_indices is None:
        node_indices = tuple(range(number_of_nodes))
        network_connectivity_numpy = connectivity_numpy
    else:
        node_indices = tuple(node_indices)
        network_connectivity_numpy = torch.as_tensor(network_connectivity_matrix).to(torch.int64).cpu().numpy()

    ternary = ternary_table(marginalize_by_connectivity(state_by_node_tpm, connectivity_numpy).to(
        device=device, dtype=dtype))
    cause_ternary = ternary_table(marginalize_by_connectivity(cause_state_by_node_tpm, connectivity_numpy).to(
        device=device, dtype=dtype))
    subsets = all_subsets(number_of_nodes)
    network_state_on_device = torch.tensor(network_state, dtype=torch.int64, device=device)

    # The system state on every purview as a little-endian index, for the congruence check.
    cause_state_indices = torch.zeros(len(subsets), dtype=torch.int64)
    effect_state_indices = torch.zeros(len(subsets), dtype=torch.int64)
    for subset_index in range(len(subsets)):
        for position in range(len(subsets[subset_index])):
            cause_state_indices[subset_index] += system_cause_state[subsets[subset_index][position]] << position
            effect_state_indices[subset_index] += system_effect_state[subsets[subset_index][position]] << position
    cause_state_indices = cause_state_indices.to(device)
    effect_state_indices = effect_state_indices.to(device)

    # PyPhi's purview order, only needed to resolve ties.
    subset_index_of = {}
    for subset_index in range(len(subsets)):
        subset_index_of[subsets[subset_index]] = subset_index
    cause_rank = torch.full((len(subsets), len(subsets)), float("inf"), dtype=dtype)
    effect_rank = torch.full((len(subsets), len(subsets)), float("inf"), dtype=dtype)
    local_index_of_node = {}
    for position in range(len(node_indices)):
        local_index_of_node[node_indices[position]] = position
    for mechanism_index in range(len(subsets)):
        global_mechanism = []
        for position in range(len(subsets[mechanism_index])):
            global_mechanism.append(node_indices[subsets[mechanism_index][position]])
        for direction in ("cause", "effect"):
            order = purviews_in_pyphi_order(direction, tuple(global_mechanism), network_connectivity_numpy,
                                            node_indices)
            for position in range(len(order)):
                local_purview = []
                for node_position in range(len(order[position])):
                    local_purview.append(local_index_of_node[order[position][node_position]])
                if direction == "cause":
                    cause_rank[mechanism_index][subset_index_of[tuple(local_purview)]] = position
                else:
                    effect_rank[mechanism_index][subset_index_of[tuple(local_purview)]] = position

    # ---------- distinctions, all on the device ----------
    cause_tables = mechanism_purview_tables(cause_ternary, network_state_on_device, "cause", number_of_nodes,
                                            cause_state_indices, tolerance)
    effect_tables = mechanism_purview_tables(ternary, network_state_on_device, "effect", number_of_nodes,
                                             effect_state_indices, tolerance)
    cause_phi, cause_purview, cause_state_index, cause_exists = maximally_irreducible(
        cause_tables[0], cause_tables[1], cause_tables[2], cause_rank.to(device), cause_state_indices,
        check_congruence, tolerance)
    effect_phi, effect_purview, effect_state_index, effect_exists = maximally_irreducible(
        effect_tables[0], effect_tables[1], effect_tables[2], effect_rank.to(device), effect_state_indices,
        check_congruence, tolerance)

    # One transfer to the CPU at the end.
    distinction_phi = torch.minimum(cause_phi, effect_phi).cpu().tolist()
    cause_phi = cause_phi.cpu().tolist()
    effect_phi = effect_phi.cpu().tolist()
    cause_purview = cause_purview.cpu().tolist()
    effect_purview = effect_purview.cpu().tolist()
    cause_state_index = cause_state_index.cpu().tolist()
    effect_state_index = effect_state_index.cpu().tolist()
    exists = (cause_exists & effect_exists).cpu().tolist()

    for mechanism_index in range(len(subsets)):
        if distinction_phi[mechanism_index] <= tolerance or not exists[mechanism_index]:
            continue
        cause_nodes = subsets[cause_purview[mechanism_index]]
        effect_nodes = subsets[effect_purview[mechanism_index]]
        cause_state = []
        cause_units = set()
        for position in range(len(cause_nodes)):
            cause_state.append((cause_state_index[mechanism_index] >> position) & 1)
            cause_units.add((cause_nodes[position], cause_state[position]))
        effect_state = []
        effect_units = set()
        for position in range(len(effect_nodes)):
            effect_state.append((effect_state_index[mechanism_index] >> position) & 1)
            effect_units.add((effect_nodes[position], effect_state[position]))
        mechanism_state = []
        for position in range(len(subsets[mechanism_index])):
            mechanism_state.append(network_state[subsets[mechanism_index][position]])

        result["distinctions"].append({
            "mechanism": subsets[mechanism_index],
            "mechanism_state": tuple(mechanism_state),
            "cause_purview": cause_nodes, "cause_state": tuple(cause_state), "cause_phi": cause_phi[mechanism_index],
            "effect_purview": effect_nodes, "effect_state": tuple(effect_state),
            "effect_phi": effect_phi[mechanism_index],
            "phi": distinction_phi[mechanism_index],
            "cause_units": cause_units, "effect_units": effect_units,
            "purview_union": cause_units | effect_units})
        result["sum_distinctions_phi"] += distinction_phi[mechanism_index]

    result["number_of_distinctions"] = len(result["distinctions"])
    result["sum_relations_phi"] = sum_of_relations_phi(result["distinctions"])
    result["big_phi"] = result["sum_distinctions_phi"] + result["sum_relations_phi"]
    return result
