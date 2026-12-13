import math
from pathlib import Path

import numpy as np
import yaml

from .parser import validate_dynamics, validate_outputs
from .type_definitions import (
    Constant,
    Input,
    Model,
    NumericValue,
    Parameter,
    Shape,
    State,
    Symbol,
)


def read_value(raw_value, shape: Shape) -> NumericValue:

    def validate_value_type(raw_value) -> None:
        if type(raw_value) not in (int, float, list):
            raise TypeError(
                f"Expected either a numeric value or a list, got {type(raw_value)}"
            )
        if type(raw_value) == list:
            for element in raw_value:
                validate_value_type(element)

    validate_value_type(raw_value)

    value = np.asarray(raw_value, dtype=np.float64)

    if value.shape != shape:
        raise ValueError(f"Expected input of shape {shape}, got {value.shape}.")
    if not np.isfinite(value).all():
        raise ValueError("Expected finite numeric values.")

    return value.item() if shape == () else value


def read_float(raw_value) -> float:
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        raise TypeError("Expected a real integer or float.")
    result = float(raw_value)
    if not math.isfinite(result):
        raise ValueError("Nonfinite number received")
    return float(raw_value)


def read_config(path):

    states: dict[str, State] = {}
    inputs: dict[str, Input] = {}
    constants: dict[str, Constant] = {}
    parameters: dict[str, Parameter] = {}

    with open(path, "r") as file:
        raw = yaml.safe_load(file)

        for name, state in raw.get("states", {}).items():
            states[name] = State(shape=read_shape(state["shape"]))

        for name, input in raw.get("inputs", {}).items():
            inputs[name] = Input(shape=read_shape(input["shape"]))

        for name, const in raw.get("constants", {}).items():
            shape = read_shape(const["shape"])
            constants[name] = Constant(
                shape=shape,
                value=read_value(const["value"], shape),
            )
        for name, parameter in raw.get("parameters", {}).items():
            shape = read_shape(parameter["shape"])
            parameters[name] = Parameter(
                shape=shape,
                value=(
                    read_value(parameter["value"], shape)
                    if "value" in parameter
                    else None
                ),
            )
        dynamics = raw.get("dynamics", {})
        outputs = raw.get("outputs", {})
    return states, inputs, constants, parameters, dynamics, outputs


def read_shape(raw: object) -> Shape:
    if type(raw) != list:
        raise TypeError(
            f"Shape must be a list of integers, got shape {raw} of type {type(raw)}"
        )
    if len(raw) > 2:
        raise NotImplementedError(f"Tensors are not supported yet. Got shape {raw}")

    for dim in raw:
        if type(dim) != int:
            raise TypeError(f"Shape definitions must be integer, got {type(dim)}.")
        if dim <= 0:
            raise ValueError(f"Shape must be strictly positive, got {raw}: {dim}<=0")
    return tuple(raw)


def load_conf(path: Path) -> Model:
    states, inputs, constants, parameters, dynamics, out = read_config(path)
    symbols: dict[str, Symbol] = {}
    for symbol in (states, inputs, constants, parameters):
        duplicates = symbols.keys() & symbol.keys()
        if duplicates:
            raise ValueError(f"Duplicate items: {sorted(duplicates)}")
        symbols.update(symbol)

    equations = validate_dynamics(dynamics, states, symbols)
    outputs = validate_outputs(out, symbols)
    return Model(
        states=states,
        inputs=inputs,
        parameters=parameters,
        constants=constants,
        dynamics=equations,
        outputs=outputs,
    )
