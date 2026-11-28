"""System cuts for φ_s and mechanism partitions for the distinctions of Φ."""

import torch


PARTITION_SCHEMES = ["all", "bipartitions", "cut_one", "queyranne", "spectral"]

_mechanism_partition_cache = {}


def set_partitions(elements):
    """All ways to split ``elements`` into non-empty groups."""
    partitions = [[]]
    for element_index in range(len(elements)):
        new_partitions = []
        for partition_index in range(len(partitions)):
            for block_index in range(len(partitions[partition_index])):
                new_partition = []
                for copied_block_index in range(len(partitions[partition_index])):
                    new_partition.append(list(partitions[partition_index][copied_block_index]))
                new_partition[block_index].append(elements[element_index])
                new_partitions.append(new_partition)
            new_partition = []
            for copied_block_index in range(len(partitions[partition_index])):
                new_partition.append(list(partitions[partition_index][copied_block_index]))
            new_partition.append([elements[element_index]])
            new_partitions.append(new_partition)
        partitions = new_partitions
    return partitions


def set_partition_labels(number_of_nodes):
    """Every set partition of the nodes as "group number of each node", plus the number of groups.

    Node 0 is always in group 0.
    """
    labels = torch.zeros((1, 1), dtype=torch.int64)
    maxima = torch.zeros(1, dtype=torch.int64)
    for position in range(1, number_of_nodes):
        counts = maxima + 2
        new_values = (torch.arange(int(counts.sum()), dtype=torch.int64)
                      - torch.repeat_interleave(torch.cumsum(counts, dim=0) - counts, counts))
        labels = torch.cat([torch.repeat_interleave(labels, counts, dim=0), new_values[:, None]], dim=1)
        maxima = torch.maximum(torch.repeat_interleave(maxima, counts), new_values)
    return labels, maxima + 1


def bipartition_labels(groups_in_first_part, number_of_nodes):
    """Labels of two-part cuts. Each entry of ``groups_in_first_part`` is a set of nodes forming one part."""
    labels = torch.zeros((len(groups_in_first_part), number_of_nodes), dtype=torch.int64)
    for group_index in range(len(groups_in_first_part)):
        for node in range(number_of_nodes):
            if (node in groups_in_first_part[group_index]) != (0 in groups_in_first_part[group_index]):
                labels[group_index][node] = 1
    return labels


def bipartition_groups(number_of_nodes):
    """Every two-part cut once (the part without node 0)."""
    groups_in_first_part = []
    for mask in range(1, 2 ** (number_of_nodes - 1)):
        group = set()
        for node in range(1, number_of_nodes):
            if (mask >> (node - 1)) & 1:
                group.add(node)
        groups_in_first_part.append(group)
    return groups_in_first_part


def cut_one_groups(number_of_nodes):
    """Every "one node against the rest" cut."""
    if number_of_nodes == 2:
        return [{1}]
    groups_in_first_part = []
    for node in range(number_of_nodes):
        groups_in_first_part.append({node})
    return groups_in_first_part


def spectral_groups(state_by_node_tpm, connectivity_matrix):
    """Cuts along the Fiedler vector of the influence graph.

    ``influence[i][j]`` is the mean of ``|P(j ON | i ON) - P(j ON | i OFF)|`` over the other nodes.
    Nodes are sorted by the Fiedler vector of the symmetrised graph and the ``n - 1`` cuts
    "first k nodes against the rest" are returned.
    """
    number_of_nodes = state_by_node_tpm.shape[1]
    all_rows = torch.arange(2 ** number_of_nodes, device=state_by_node_tpm.device)
    influence = torch.zeros((number_of_nodes, number_of_nodes), dtype=torch.float64)
    for source in range(number_of_nodes):
        rows_with_source_on = all_rows[((all_rows >> source) & 1) == 1]
        difference = state_by_node_tpm[rows_with_source_on] - state_by_node_tpm[rows_with_source_on ^ (1 << source)]
        influence[source] = difference.abs().mean(dim=0).to(torch.float64).cpu()
    influence = influence * (connectivity_matrix.cpu() > 0)
    symmetric = influence + influence.T
    laplacian = torch.diag(symmetric.sum(dim=1)) - symmetric
    order = torch.argsort(torch.linalg.eigh(laplacian).eigenvectors[:, 1]).tolist()
    groups_in_first_part = []
    for split in range(1, number_of_nodes):
        first_part = set()
        for position in range(split):
            first_part.add(order[position])
        groups_in_first_part.append(first_part)
    return groups_in_first_part


def mechanism_partition_index(mechanism_size, purview_size, device, dtype):
    """Every IIT 4.0 partition of a (mechanism, purview) pair as indexes into a table of part probabilities.

    The mechanism is split into k groups plus an empty group, and every purview node goes to one of the
    k + 1 groups. If the mechanism is not split (k = 1), the whole purview must go to the empty group.
    ``parts_index[partition, part] = mechanism_mask * 2**purview_size + purview_mask``.
    Also returns the number of cut connections of each partition (at least 1), used for normalisation.
    """
    key = (mechanism_size, purview_size, str(device), dtype)
    if key in _mechanism_partition_cache:
        return _mechanism_partition_cache[key]

    parts_index_chunks = []
    connections_chunks = []
    mechanism_set_partitions = set_partitions(list(range(mechanism_size)))
    for set_partition_index in range(len(mechanism_set_partitions)):
        blocks = mechanism_set_partitions[set_partition_index] + [[]]
        assignment_numbers = torch.arange(len(blocks) ** purview_size, dtype=torch.int64)
        digits = torch.zeros((len(assignment_numbers), purview_size), dtype=torch.int64)
        for position in range(purview_size):
            digits[:, position] = (assignment_numbers // (len(blocks) ** position)) % len(blocks)

        parts_index = torch.zeros((len(assignment_numbers), mechanism_size + 1), dtype=torch.int64)
        connections_cut = torch.zeros(len(assignment_numbers), dtype=torch.float64)
        for block_index in range(len(blocks)):
            mechanism_mask = 0
            for position in range(len(blocks[block_index])):
                mechanism_mask += 1 << blocks[block_index][position]
            purview_mask = ((digits == block_index).to(torch.int64)
                            * (1 << torch.arange(purview_size, dtype=torch.int64))).sum(dim=1)
            parts_index[:, block_index] = mechanism_mask * (2 ** purview_size) + purview_mask
            connections_cut += len(blocks[block_index]) * (purview_size - (digits == block_index).sum(dim=1))

        if len(blocks) == 2:
            keep = (digits == 0).sum(dim=1) == 0
            parts_index = parts_index[keep]
            connections_cut = connections_cut[keep]
        parts_index_chunks.append(parts_index)
        connections_chunks.append(connections_cut)

    _mechanism_partition_cache[key] = (
        torch.cat(parts_index_chunks).to(device),
        torch.clamp(torch.cat(connections_chunks), min=1.0).to(device=device, dtype=dtype))
    return _mechanism_partition_cache[key]
