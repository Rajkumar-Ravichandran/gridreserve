"""Choose and score a demand buffer using historical forecast errors."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class BufferPolicy:
    """Costs per MW-hour under an illustrative asymmetric loss."""

    shortage_cost: float
    surplus_cost: float

    def __post_init__(self) -> None:
        for cost in (self.shortage_cost, self.surplus_cost):
            if not math.isfinite(cost) or cost <= 0:
                raise ValueError("costs must be finite and positive")

    def recommend(self, prior_errors_mw: Iterable[float]) -> float:
        errors = sorted(prior_errors_mw)
        if not errors or any(not math.isfinite(error) for error in errors):
            raise ValueError("historical errors must be nonempty and finite")
        shortage = Fraction(str(self.shortage_cost))
        surplus = Fraction(str(self.surplus_cost))
        rank = math.ceil(len(errors) * shortage / (shortage + surplus))
        return max(0.0, errors[rank - 1])

    def loss(self, actual_error_mw: float, buffer_mw: float) -> float:
        if not math.isfinite(actual_error_mw):
            raise ValueError("actual error must be finite")
        if not math.isfinite(buffer_mw) or buffer_mw < 0:
            raise ValueError("buffer must be finite and nonnegative")
        residual = actual_error_mw - buffer_mw
        return self.shortage_cost * max(0.0, residual) + self.surplus_cost * max(0.0, -residual)
