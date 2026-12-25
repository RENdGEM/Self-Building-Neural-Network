"""The surprise rule: how unexpected the recent loss is sets the step sizes."""
from __future__ import annotations

import numpy as np

PHI = (1 + 5 ** 0.5) / 2      # only a unit for the logarithm. Tests found nothing special about it.


class Surprise:
    """m = log(recent loss / long-run loss). Above zero means "this is worse than I am used to".

    The output layer then learns faster (exponent `out`, above zero) and the hidden layers slower (`hidden`, below
    zero): when only the meaning of the labels has changed, the features are still good and should not be torn up.
    Both factors stay between PHI**-3 and PHI**3, about 0.24 and 4.24.
    """

    def __init__(self, out: float, hidden: float, fast: float = 0.5, slow: float = 0.002, start: float = 2.3):
        self.out, self.hidden, self.fast, self.slow = out, hidden, fast, slow
        self.recent = self.usual = start

    def factors(self, loss: float) -> tuple[float, float]:
        """Take in the loss of this step, return (factor for the output layer, factor for the hidden layers)."""
        self.recent += self.fast * (loss - self.recent)
        self.usual += self.slow * (loss - self.usual)
        m = np.log(self.recent / self.usual) / np.log(PHI)
        return tuple(float(PHI ** min(max(m * power, -3), 3)) for power in (self.out, self.hidden))
