"""Graph helpers. ``block_cm`` and ``block_reducible`` are ports of the PyPhi functions of the same name."""

import numpy
import torch


_purview_order_cache = {}
_set_order_cache = {}


def is_strongly_connected(connectivity_matrix):
    """Whether every node can reach every other node along the connections."""
    reachable = (connectivity_matrix > 0) | torch.eye(len(connectivity_matrix), dtype=torch.bool)
    for step in range(len(connectivity_matrix)):
        reachable = reachable | ((reachable.to(torch.int64) @ reachable.to(torch.int64)) > 0)
    return bool(reachable.all())


def block_cm(connectivity_matrix):
    """Whether the (rectangular) connectivity matrix can be arranged into disconnected blocks."""
    if numpy.any(connectivity_matrix.sum(1) == 0):
        return True
    if numpy.all(connectivity_matrix.sum(1) == 1):
        return True

    outputs = list(range(connectivity_matrix.shape[1]))
    sources = [numpy.argmax(connectivity_matrix.sum(1))]
    sinks = numpy.where(connectivity_matrix[sources, :].sum(0))[0]
    sink_inputs = numpy.where(connectivity_matrix[:, sinks].sum(1))[0]
    while True:
        if numpy.array_equal(sink_inputs, sources):
            return True
        sources = sink_inputs
        sinks = numpy.where(connectivity_matrix[sources, :].sum(0))[0]
        sink_inputs = numpy.where(connectivity_matrix[:, sinks].sum(1))[0]
        if numpy.array_equal(sinks, outputs):
            return False


def block_reducible(connectivity_matrix, sources, targets):
    """Whether the connections from ``sources`` to ``targets`` are trivially reducible."""
    if len(sources) == 0 or len(targets) == 0:
        return True
    connectivity_matrix = connectivity_matrix[numpy.ix_(sources, targets)]
    if not connectivity_matrix.sum(0).all() or not connectivity_matrix.sum(1).all():
        return True
    if len(sources) > 1 and len(targets) > 1:
        return block_cm(connectivity_matrix)
    return False


def purviews_in_pyphi_order(direction, mechanism, network_connectivity_matrix, subsystem_nodes):
    """The purviews of a mechanism in the order PyPhi visits them, in network (global) node indexes.

    PyPhi takes the power set of all network nodes, drops trivially reducible purviews, puts the rest in a
    Python ``set``, iterates over that set and keeps the purviews inside the subsystem. The order only matters
    for resolving ties, but it is reproduced exactly, so ``mechanism`` and ``subsystem_nodes`` must be global
    node indexes and ``network_connectivity_matrix`` (a numpy integer array) the matrix of the whole network.
    """
    key = (direction, tuple(mechanism), tuple(subsystem_nodes), network_connectivity_matrix.tobytes(),
           network_connectivity_matrix.shape)
    if key in _purview_order_cache:
        return _purview_order_cache[key]

    number_of_nodes = len(network_connectivity_matrix)
    ordered = [()]
    for size in range(1, number_of_nodes + 1):
        for mask in range(1, 2 ** number_of_nodes):
            subset = []
            for node in range(number_of_nodes):
                if (mask >> node) & 1:
                    subset.append(node)
            if len(subset) == size:
                ordered.append(tuple(subset))
    ordered.sort(key=lambda subset: (len(subset), subset))

    irreducible = []
    for purview_index in range(len(ordered)):
        if direction == "cause":
            reducible = block_reducible(network_connectivity_matrix, ordered[purview_index], mechanism)
        else:
            reducible = block_reducible(network_connectivity_matrix, mechanism, ordered[purview_index])
        if not reducible:
            irreducible.append(ordered[purview_index])

    if tuple(irreducible) not in _set_order_cache:
        _set_order_cache[tuple(irreducible)] = list(set(irreducible))
    inside_subsystem = []
    for purview_index in range(len(_set_order_cache[tuple(irreducible)])):
        purview = _set_order_cache[tuple(irreducible)][purview_index]
        is_inside = True
        for position in range(len(purview)):
            if purview[position] not in subsystem_nodes:
                is_inside = False
        if is_inside:
            inside_subsystem.append(purview)
    _purview_order_cache[key] = inside_subsystem
    return inside_subsystem
