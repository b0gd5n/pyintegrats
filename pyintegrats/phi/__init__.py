"""GPU computation of IIT 4.0 integrated information with PyTorch.

* :func:`small_phi` gives the system integrated information φ_s (``pyphi.new_big_phi.sia``).
* :func:`big_phi` gives the structure integrated information Φ and the Φ-structure
  (``pyphi.new_big_phi.phi_structure``).

Both take a state-by-node TPM with little-endian rows, a state and a connectivity matrix, exactly as PyPhi.
"""

from pyintegrats.phi._common import PRECISIONS
from pyintegrats.phi.big_phi import big_phi
from pyintegrats.phi.partitions import PARTITION_SCHEMES
from pyintegrats.phi.small_phi import small_phi

__all__ = ["small_phi", "big_phi", "PARTITION_SCHEMES", "PRECISIONS"]
