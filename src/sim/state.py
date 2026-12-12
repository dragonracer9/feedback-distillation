from math import prod

import numpy as np
import numpy.typing as npt

from .type_definitions import Model, NumericValue, State
from .evaluate import evaluate


def build_state_layout(
    states: dict[str, State],
) -> tuple[dict[str, slice], int]:
    layout: dict[str, slice] = {}
    offset = 0

    for name, state in states.items():
        size = prod(state.shape)
        layout[name] = slice(offset, offset + size)
        offset += size

    return layout, offset


def unpack_states(
    x: npt.NDArray[np.float64],
    states: dict[str, State],
    layout: dict[str, slice],
) -> dict[str, NumericValue]:
    unpacked: dict[str, NumericValue] = {}
    for name, state in states.items():
        value = x[layout[name]].reshape(state.shape)
        unpacked[name] = float(value.item()) if state.shape == () else value
    return unpacked


def pack_states(
    values: dict[str, NumericValue],
    states: dict[str, State],
    layout: dict[str, slice],
    size: int,
) -> npt.NDArray[np.float64]:
    packed = np.empty(size, dtype=np.float64)

    for name in states:
        value = np.asarray(values[name], dtype=np.float64)
        packed[layout[name]] = value.reshape(-1)
    return packed


def make_rhs(
    model: Model,
    fixed_values: dict[str, NumericValue],
):
    layout, size = build_state_layout(model.states)

    def rhs(t: float, x: npt.NDArray[np.float64]):
        states = unpack_states(x, model.states, layout)
        values = fixed_values | states

        derivatives = {
            name: evaluate(expression, values)
            for name, expression in model.dynamics.items()
        }

        return pack_states(derivatives, model.states, layout, size)

    return rhs
