from math import prod

import numpy as np
import numpy.typing as npt

from .type_definitions import (
    Experiment,
    InstanceValues,
    StateKey,
)


def build_state_layout(
    experiment: Experiment,
) -> tuple[dict[StateKey, slice], int]:
    layout: dict[StateKey, slice] = {}
    offset: int = 0

    for instance_name, model in experiment.models.items():
        for name, state in model.states.items():
            size = prod(state.shape)
            layout[(instance_name, name)] = slice(offset, offset + size)
            offset += size

    return layout, offset


def unpack_states(
    x: npt.NDArray[np.float64],
    layout: dict[StateKey, slice],
    experiment: Experiment,
) -> InstanceValues:
    unpacked: InstanceValues = {name: {} for name in experiment.models}
    for (instance_name, state_name), location in layout.items():
        state = experiment.models[instance_name].states[state_name]
        value = x[location].reshape(state.shape)
        unpacked[instance_name][state_name] = (
            float(value.item()) if state.shape == () else value
        )
    return unpacked


def pack_states(
    values: InstanceValues,
    layout: dict[StateKey, slice],
    size: int,
) -> npt.NDArray[np.float64]:
    packed = np.empty(size, dtype=np.float64)

    for (instance_name, state_name), location in layout.items():
        value = np.asarray(values[instance_name][state_name], dtype=np.float64)
        packed[location] = value.reshape(-1)
    return packed
