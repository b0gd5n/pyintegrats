"""System integrated information φ_s (IIT 4.0) on the GPU, matching ``pyphi.new_big_phi.sia``."""

import torch

from pyintegrats.phi._common import (TOLERANCES, bits_table, powers_of_three, precision_to_dtype, resolve_device,
                                     rows_for_kept_inputs, state_probabilities, ternary_table)
from pyintegrats.phi.connectivity import is_strongly_connected
from pyintegrats.phi.partitions import (PARTITION_SCHEMES, bipartition_groups, bipartition_labels, cut_one_groups,
                                        set_partition_labels, spectral_groups)


DIRECTION_NAMES = ["CAUSE (inputs to the part are cut)",
                   "EFFECT (outputs of the part are cut)",
                   "BIDIRECTIONAL (everything is cut)"]


def cut_phis(node_labels, node_directions, context):
    """φ and normalised φ of a batch of cuts, given the part of every node and the direction of every part."""
    # cuts[b, i, j] means that the connection i -> j is cut.
    cuts = ((node_labels[:, :, None] != node_labels[:, None, :])
            & ((node_directions[:, None, :] != 1) | (node_directions[:, :, None] != 0)))
    kept_inputs = context["connectivity"][None] * (~cuts)
    effect_rows = (kept_inputs * context["input_weights"][0][None, :, None]).sum(dim=1)
    cause_rows = (kept_inputs * context["input_weights"][1][None, :, None]).sum(dim=1)
    del kept_inputs

    effect_phi = context["effect_forward"][context["effect_index"]] * torch.nan_to_num(torch.log2(
        context["effect_forward"][context["effect_index"]] / state_probabilities(
            context["ternary"], effect_rows, context["all_states"][context["effect_index"]])), nan=0.0)
    cause_phi = context["cause_selectivity"][context["cause_index"]] * torch.nan_to_num(torch.log2(
        context["cause_forward"][context["cause_index"]] / state_probabilities(
            context["cause_ternary"], cause_rows, context["current_state"])), nan=0.0)
    phi = torch.minimum(cause_phi, effect_phi)
    return phi, phi / cuts.sum(dim=(1, 2))


def minimum_normalized_phi_of_bipartitions(groups_in_first_part, number_of_nodes, context):
    """For every two-part cut, the minimum normalised φ over all 9 direction combinations."""
    labels = bipartition_labels(groups_in_first_part, number_of_nodes).to(context["connectivity"].device)
    direction_codes = torch.arange(9, device=labels.device)
    node_labels = labels.repeat_interleave(9, dim=0)
    node_directions = ((direction_codes.repeat(len(labels)))[:, None] // (3 ** node_labels)) % 3
    phi, normalized_phi = cut_phis(node_labels, node_directions, context)
    return normalized_phi.reshape(len(labels), 9).min(dim=1).values.cpu()


def queyranne_groups(number_of_nodes, context):
    """Candidate cuts from Queyranne's algorithm (Kitazono, Kanai and Oizumi, 2018).

    The algorithm is exact for symmetric submodular functions. φ is not submodular, but in practice the
    minimum information partition is found most of the time. Every pass finds a "pendent pair" (t, u),
    keeps the cut "u against the rest" as a candidate and merges t and u.
    """
    groups = []
    for node in range(number_of_nodes):
        groups.append({node})
    candidates = []
    evaluations_quantity = 0
    while len(groups) >= 2:
        order = [groups[0]]
        accumulated = set(groups[0])
        remaining = []
        for group_index in range(1, len(groups)):
            remaining.append(groups[group_index])
        while len(remaining) > 1:
            joined_sets = []
            single_sets = []
            for remaining_index in range(len(remaining)):
                joined_sets.append(accumulated | remaining[remaining_index])
                single_sets.append(remaining[remaining_index])
            joined_values = minimum_normalized_phi_of_bipartitions(joined_sets, number_of_nodes, context)
            single_values = minimum_normalized_phi_of_bipartitions(single_sets, number_of_nodes, context)
            evaluations_quantity += 18 * len(remaining)
            best_remaining_index = int(torch.argmin(joined_values - single_values))
            order.append(remaining[best_remaining_index])
            accumulated = accumulated | remaining[best_remaining_index]
            remaining.pop(best_remaining_index)
        order.append(remaining[0])
        candidates.append(set(order[len(order) - 1]))
        new_groups = []
        for group_index in range(len(groups)):
            if groups[group_index] != order[len(order) - 2] and groups[group_index] != order[len(order) - 1]:
                new_groups.append(groups[group_index])
        new_groups.append(order[len(order) - 2] | order[len(order) - 1])
        groups = new_groups
    return candidates, evaluations_quantity


def describe_cut(node_labels_of_cut, directions_of_parts, node_names):
    parts_text = []
    for part_index in range(len(directions_of_parts)):
        names = ""
        for node in range(len(node_labels_of_cut)):
            if node_labels_of_cut[node] == part_index:
                names += node_names[node]
        parts_text.append("{" + names + "}: " + DIRECTION_NAMES[directions_of_parts[part_index]])
    return " | ".join(parts_text)


@torch.no_grad()
def small_phi(state_by_node_tpm, state, connectivity_matrix=None, cause_state_by_node_tpm=None,
              precision="float64", partition_scheme="all", device=None, node_names=None,
              batch_size=2 ** 18, stop_when_reducible=True, stop_when_no_information=True):
    """System integrated information φ_s of a system in a state (IIT 4.0).

    Args:
        state_by_node_tpm: TPM of shape ``(2**n, n)``, little-endian rows as in PyPhi.
        state: current state, a sequence of n zeros and ones.
        connectivity_matrix: ``(n, n)``, ``[i][j] = 1`` if node i influences node j. ``None`` means all to all.
        cause_state_by_node_tpm: TPM used on the cause side. For a subsystem PyPhi uses a backward TPM there,
            in which the background is averaged out with weight P(current state | background).
            ``None`` means the same TPM as on the effect side.
        precision: ``"float64"`` (matches PyPhi), ``"float32"`` (faster) or ``"bfloat16"`` (fastest, coarse).
        partition_scheme: ``"all"`` searches every cut like PyPhi. ``"bipartitions"``, ``"cut_one"``,
            ``"queyranne"`` and ``"spectral"`` are approximations that search fewer cuts.
        device: ``"cuda"``, ``"cpu"`` or ``None`` (CUDA when available).
        stop_when_reducible: return as soon as a cut with φ = 0 is found.
        stop_when_no_information: like ``pyphi.config.SHORTCIRCUIT_SIA``. Return early when the system
            specifies no cause or no effect.

    Returns:
        A dict with ``"phi"``, ``"reducible"``, ``"cause_state"``, ``"effect_state"``, ``"cause_information"``,
        ``"effect_information"``, ``"mip_parts"``, ``"mip_directions"``, ``"mip_cut_matrix"``, ``"mip_text"``,
        ``"number_of_cuts"`` and ``"system_state_specified"``.
    """
    device = resolve_device(device)
    dtype = precision_to_dtype(precision)
    tolerance = TOLERANCES[dtype]
    state_by_node_tpm = torch.as_tensor(state_by_node_tpm, dtype=torch.float64).to(device=device, dtype=dtype)
    number_of_nodes = state_by_node_tpm.shape[1]
    if connectivity_matrix is None:
        connectivity_matrix = torch.ones((number_of_nodes, number_of_nodes))
    connectivity_matrix = torch.as_tensor(connectivity_matrix, dtype=torch.float64).cpu()
    if node_names is None:
        node_names = []
        for node in range(number_of_nodes):
            node_names.append("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[node])

    result = {"phi": 0.0, "reducible": True, "cause_state": None, "effect_state": None,
              "cause_information": 0.0, "effect_information": 0.0,
              "mip_parts": None, "mip_directions": None, "mip_cut_matrix": None, "mip_text": None,
              "number_of_cuts": 0, "system_state_specified": True}
    ternary = ternary_table(state_by_node_tpm)
    if cause_state_by_node_tpm is None:
        cause_ternary = ternary
    else:
        cause_ternary = ternary_table(torch.as_tensor(cause_state_by_node_tpm, dtype=torch.float64).to(
            device=device, dtype=dtype))
    connectivity = (connectivity_matrix > 0).to(device=device, dtype=torch.int64)
    current_state = torch.as_tensor(state, dtype=torch.int64).to(device)
    all_states = bits_table(number_of_nodes, device)

    # ---------- 1. Cause and effect states of the system, maximum intrinsic information ----------
    effect_forward = state_probabilities(
        ternary, torch.broadcast_to(rows_for_kept_inputs(connectivity, current_state), all_states.shape), all_states)
    rows_for_every_state = rows_for_kept_inputs(connectivity[None], all_states)
    effect_unconstrained = state_probabilities(
        ternary, rows_for_every_state[:, None, :], all_states[None, :, :]).mean(dim=0)
    effect_intrinsic = effect_forward * torch.nan_to_num(torch.log2(effect_forward / effect_unconstrained), nan=0.0)

    cause_forward = state_probabilities(cause_ternary, rows_for_every_state, current_state)
    cause_selectivity = cause_forward / cause_forward.sum()
    cause_intrinsic = cause_selectivity * torch.nan_to_num(torch.log2(cause_forward / cause_forward.mean()), nan=0.0)

    # Ties go to the first state in order, as in PyPhi.
    effect_index = int(torch.argmax((effect_intrinsic >= effect_intrinsic.max() - tolerance).to(torch.int64)))
    cause_index = int(torch.argmax((cause_intrinsic >= cause_intrinsic.max() - tolerance).to(torch.int64)))
    result["effect_state"] = tuple(all_states[effect_index].cpu().tolist())
    result["cause_state"] = tuple(all_states[cause_index].cpu().tolist())
    result["effect_information"] = float(effect_intrinsic[effect_index])
    result["cause_information"] = float(cause_intrinsic[cause_index])

    # The cause and effect states are always computed because Φ needs them.
    # As in PyPhi, a disconnected system and a single node without a self loop have no specified system state
    # (system_state_specified = False), and then Φ is built without the congruence check.
    if number_of_nodes == 1:
        if connectivity_matrix[0][0] <= 0:
            result["system_state_specified"] = False
            return result
        # A single node with a self loop. The only cut, "Complete", cuts the loop and leaves it without inputs.
        no_inputs_rows = torch.zeros((1, 1), dtype=torch.int64, device=device)
        effect_phi = effect_forward[effect_index] * torch.nan_to_num(torch.log2(
            effect_forward[effect_index] / state_probabilities(ternary, no_inputs_rows, all_states[effect_index])),
            nan=0.0)
        cause_phi = cause_selectivity[cause_index] * torch.nan_to_num(torch.log2(
            cause_forward[cause_index] / state_probabilities(cause_ternary, no_inputs_rows, current_state)), nan=0.0)
        result["number_of_cuts"] = 1
        result["mip_parts"] = [(0,)]
        result["mip_directions"] = [2]
        result["mip_cut_matrix"] = torch.ones((1, 1), dtype=torch.int64)
        result["mip_text"] = "Complete"
        if float(torch.minimum(cause_phi, effect_phi)[0]) > tolerance:
            result["phi"] = float(torch.minimum(cause_phi, effect_phi)[0])
            result["reducible"] = False
        return result
    if not is_strongly_connected(connectivity_matrix):
        result["system_state_specified"] = False
        return result
    if stop_when_no_information and (
            result["effect_information"] <= tolerance or result["cause_information"] <= tolerance):
        return result

    # ---------- 2. Cuts in batches on the GPU ----------
    input_weights = torch.stack([(1 + current_state) * powers_of_three(number_of_nodes, device),
                                 (1 + all_states[cause_index]) * powers_of_three(number_of_nodes, device)])
    context = {"connectivity": connectivity, "input_weights": input_weights, "ternary": ternary,
               "cause_ternary": cause_ternary, "effect_forward": effect_forward, "effect_index": effect_index,
               "cause_forward": cause_forward, "cause_selectivity": cause_selectivity, "cause_index": cause_index,
               "all_states": all_states, "current_state": current_state}

    if partition_scheme == "all":
        labels, number_of_parts = set_partition_labels(number_of_nodes)
    else:
        if partition_scheme == "bipartitions":
            groups_in_first_part = bipartition_groups(number_of_nodes)
        elif partition_scheme == "cut_one":
            groups_in_first_part = cut_one_groups(number_of_nodes)
        elif partition_scheme == "queyranne":
            groups_in_first_part, evaluations_quantity = queyranne_groups(number_of_nodes, context)
            result["number_of_cuts"] += evaluations_quantity
        elif partition_scheme == "spectral":
            groups_in_first_part = spectral_groups(state_by_node_tpm, connectivity_matrix)
        else:
            raise ValueError("partition_scheme must be one of " + str(PARTITION_SCHEMES))
        labels = bipartition_labels(groups_in_first_part, number_of_nodes)
        number_of_parts = torch.full((len(labels),), 2, dtype=torch.int64)

    best_normalized_phi = torch.tensor(float("inf"), dtype=dtype, device=device)
    best_phi = torch.tensor(0.0, dtype=dtype, device=device)
    best_parts_count = torch.tensor(0, dtype=torch.int64, device=device)
    best_cut_number = torch.tensor(0, dtype=torch.int64, device=device)
    reducible = torch.tensor(False, device=device)

    for parts_count in range(2, number_of_nodes + 1):
        labels_on_device = labels[number_of_parts == parts_count].to(device)
        if len(labels_on_device) == 0:
            continue
        total = len(labels_on_device) * 3 ** parts_count
        for start in range(0, total, batch_size):
            cut_numbers = torch.arange(start, min(start + batch_size, total), dtype=torch.int64, device=device)
            node_labels = labels_on_device[cut_numbers // (3 ** parts_count)]
            node_directions = ((cut_numbers % (3 ** parts_count))[:, None] // (3 ** node_labels)) % 3
            phi, normalized_phi = cut_phis(node_labels, node_directions, context)

            reducible = reducible | (phi <= tolerance).any()
            # The MIP of the batch is the minimum normalised φ, ties go to the larger φ.
            batch_minimum = normalized_phi.min()
            batch_index = torch.argmax(torch.where(
                torch.abs(normalized_phi - batch_minimum) <= tolerance, phi, float("-inf")))
            better = ((batch_minimum < best_normalized_phi - tolerance)
                      | ((torch.abs(batch_minimum - best_normalized_phi) <= tolerance) & (phi[batch_index] > best_phi)))
            best_normalized_phi = torch.where(better, batch_minimum, best_normalized_phi)
            best_phi = torch.where(better, phi[batch_index], best_phi)
            best_parts_count = torch.where(better, parts_count, best_parts_count)
            best_cut_number = torch.where(better, cut_numbers[batch_index], best_cut_number)
            result["number_of_cuts"] += len(cut_numbers)

            if stop_when_reducible and bool(reducible):
                return result

    # ---------- 3. Answer ----------
    parts_count = int(best_parts_count)
    node_labels_of_cut = labels[number_of_parts == parts_count][int(best_cut_number) // (3 ** parts_count)].tolist()
    directions_of_parts = []
    for part_index in range(parts_count):
        directions_of_parts.append((int(best_cut_number) % (3 ** parts_count)) // (3 ** part_index) % 3)
    mip_cut_matrix = torch.zeros((number_of_nodes, number_of_nodes), dtype=torch.int64)
    for source in range(number_of_nodes):
        for target in range(number_of_nodes):
            if node_labels_of_cut[source] != node_labels_of_cut[target] and (
                    directions_of_parts[node_labels_of_cut[target]] != 1
                    or directions_of_parts[node_labels_of_cut[source]] != 0):
                mip_cut_matrix[source][target] = 1
    mip_parts = []
    for part_index in range(parts_count):
        part = []
        for node in range(number_of_nodes):
            if node_labels_of_cut[node] == part_index:
                part.append(node)
        mip_parts.append(tuple(part))

    result["mip_parts"] = mip_parts
    result["mip_directions"] = directions_of_parts
    result["mip_cut_matrix"] = mip_cut_matrix
    result["mip_text"] = describe_cut(node_labels_of_cut, directions_of_parts, node_names)
    if not bool(reducible):
        result["phi"] = float(best_phi)
        result["reducible"] = False
    return result
