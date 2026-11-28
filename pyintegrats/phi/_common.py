"""Shared tables and helpers for the GPU φ_s and Φ computations.

Conventions (the same as PyPhi):

* A state-by-node TPM has shape ``(2**n, n)``. Row ``k`` is the network state in which
  bit ``i`` of ``k`` is the state of node ``i`` (little-endian). Entry ``[k, j]`` is the
  probability that node ``j`` is ON at the next tick.
* A connectivity matrix has shape ``(n, n)``. ``[i][j] = 1`` means node ``i`` influences node ``j``.
"""

import torch


TOLERANCES = {torch.float64: 1e-12, torch.float32: 1e-6, torch.bfloat16: 1e-3}
PRECISIONS = ["float64", "float32", "bfloat16"]

_bits_table_cache = {}


def precision_to_dtype(precision):
    """Turn ``"float64"``, ``"float32"`` or ``"bfloat16"`` (or a torch dtype) into a torch dtype."""
    if precision == "float64" or precision == torch.float64:
        return torch.float64
    if precision == "float32" or precision == torch.float32:
        return torch.float32
    if precision == "bfloat16" or precision == "bf16" or precision == torch.bfloat16:
        return torch.bfloat16
    raise ValueError("precision must be one of " + str(PRECISIONS) + ", got " + str(precision))


def resolve_device(device):
    """``None`` means CUDA when it is available, otherwise CPU."""
    if device is not None:
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def all_subsets(number_of_nodes):
    """All non-empty subsets of the nodes, ordered by their bit mask."""
    subsets = []
    for mask in range(1, 2 ** number_of_nodes):
        subset = []
        for node in range(number_of_nodes):
            if (mask >> node) & 1:
                subset.append(node)
        subsets.append(tuple(subset))
    return subsets


def bits_table(number_of_bits, device):
    """``[number, position]`` is the bit at ``position`` of ``number``. Cached per size and device."""
    if (number_of_bits, str(device)) not in _bits_table_cache:
        _bits_table_cache[(number_of_bits, str(device))] = (
            (torch.arange(2 ** number_of_bits, dtype=torch.int64)[:, None]
             >> torch.arange(number_of_bits, dtype=torch.int64)) & 1).to(device)
    return _bits_table_cache[(number_of_bits, str(device))]


def powers_of_three(number_of_nodes, device):
    """Integer powers of three, so that row numbers are exact at any float precision."""
    return 3 ** torch.arange(number_of_nodes, dtype=torch.int64, device=device)


def ternary_table(state_by_node_tpm):
    """Expand a TPM so that every subset of inputs can be fixed or averaged out by one row lookup.

    The row is a base-3 code of the inputs. For input node ``i`` the digit is 0 (averaged out),
    1 (fixed to OFF) or 2 (fixed to ON), and the code is ``sum(digit_i * 3**i)``.
    The column is the output node and the value is the probability that it turns ON.
    """
    number_of_nodes = state_by_node_tpm.shape[1]
    # torch has no reshape(order="F"). A C-order reshape gives the node axes in reverse order,
    # so they are permuted back to make axis i belong to node i.
    axes_order = []
    for axis in range(number_of_nodes - 1, -1, -1):
        axes_order.append(axis)
    axes_order.append(number_of_nodes)
    table = state_by_node_tpm.reshape([2] * number_of_nodes + [number_of_nodes]).permute(axes_order)
    for axis in range(number_of_nodes):
        table = torch.stack([table.mean(dim=axis), table.select(axis, 0), table.select(axis, 1)], dim=axis)
    return table.permute(axes_order).reshape(3 ** number_of_nodes, number_of_nodes)


def rows_for_kept_inputs(kept_inputs, input_values):
    """Ternary rows when node ``j`` only sees the inputs ``i`` with ``kept_inputs[..., i, j] = 1``.

    The visible inputs are fixed to ``input_values``, all others are averaged out.
    """
    weights = (1 + input_values) * powers_of_three(kept_inputs.shape[-1], kept_inputs.device)
    return (kept_inputs * weights[..., :, None]).sum(dim=-2)


def state_probabilities(ternary, rows, output_state):
    """Probability that every node ends up in ``output_state``, node ``j`` reading ternary row ``rows[..., j]``."""
    probabilities_on = ternary[rows, torch.arange(rows.shape[-1], device=rows.device)]
    return torch.where(output_state == 1, probabilities_on, 1.0 - probabilities_on).prod(dim=-1)


def subset_products(probabilities):
    """Products over every subset of the last axis. The new last axis is the subset bit mask."""
    products = torch.ones(probabilities.shape[:-1] + (1,), dtype=probabilities.dtype, device=probabilities.device)
    for position in range(probabilities.shape[-1]):
        products = torch.cat([products, products * probabilities[..., position:position + 1]], dim=-1)
    return products


def marginalize_by_connectivity(state_by_node_tpm, connectivity_matrix):
    """Make the TPM consistent with the connectivity matrix, as PyPhi does.

    If node ``i`` is not an input of node ``j``, column ``j`` is averaged over the state of node ``i``.
    """
    number_of_nodes = state_by_node_tpm.shape[1]
    state_by_node_tpm = state_by_node_tpm.clone()
    all_rows = torch.arange(2 ** number_of_nodes, device=state_by_node_tpm.device)
    for target in range(number_of_nodes):
        for source in range(number_of_nodes):
            if connectivity_matrix[source][target] == 0:
                state_by_node_tpm[:, target] = (state_by_node_tpm[:, target]
                                                + state_by_node_tpm[all_rows ^ (1 << source), target]) / 2
    return state_by_node_tpm
