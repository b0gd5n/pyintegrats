"""Activation functions. The two binary ones pass gradients straight through their 0/1 outputs."""

import math

import torch


ACTIVATION_NAMES = ["heaviside", "probabilistic_sigmoid", "sigmoid", "tanh", "relu", "softmax", "linear"]
CORE_ACTIVATION_NAMES = ["heaviside", "probabilistic_sigmoid"]


def apply_activation(values, activation_name):
    """Apply an activation by name.

    * ``"heaviside"`` gives 0 or 1 forward and the surrogate derivative ``1 / (1 + (pi * z)**2)`` backward.
    * ``"probabilistic_sigmoid"`` samples 1 with probability ``sigmoid(z)`` forward and uses the derivative
      of ``sigmoid(z)`` backward (straight-through estimator).
    * ``"sigmoid"``, ``"tanh"``, ``"relu"``, ``"softmax"`` (last axis) and ``"linear"`` are the usual ones.
    """
    if activation_name == "heaviside":
        surrogate = torch.atan(math.pi * values) / math.pi + 0.5
        return surrogate + ((values > 0).to(values.dtype) - surrogate).detach()

    elif activation_name == "probabilistic_sigmoid":
        probabilities = torch.sigmoid(values)
        return probabilities + (torch.bernoulli(probabilities.detach()) - probabilities).detach()

    elif activation_name == "sigmoid":
        return torch.sigmoid(values)

    elif activation_name == "tanh":
        return torch.tanh(values)

    elif activation_name == "relu":
        return torch.relu(values)

    elif activation_name == "softmax":
        return torch.softmax(values, dim=-1)

    elif activation_name == "linear":
        return values

    raise ValueError("Unknown activation " + str(activation_name) + ", available " + str(ACTIVATION_NAMES))
