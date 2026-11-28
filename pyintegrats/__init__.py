"""PyIntegrats, recurrent networks with binary cores whose integrated information (IIT 4.0) is measured on the GPU."""

import os

# PyPhi is optional (only for cross-checking), but its welcome message is noisy when it is imported.
os.environ.setdefault("PYPHI_WELCOME_OFF", "yes")

from pyintegrats import phi
from pyintegrats.activations import ACTIVATION_NAMES, apply_activation
from pyintegrats.layers import INITIALIZATIONS, Activation, Delay, Dense, Integrat
from pyintegrats.population import Population

__version__ = "0.1.0"

__all__ = ["Dense", "Integrat", "Activation", "Delay", "Population", "apply_activation", "phi",
           "ACTIVATION_NAMES", "INITIALIZATIONS", "__version__"]
