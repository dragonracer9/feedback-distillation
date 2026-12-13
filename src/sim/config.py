import math
from pathlib import Path

import numpy as np

from .definitions import (
    CONNECTION_REQUIRED_FIELDS,
    CONSTANT_ALLOWED_FIELDS,
    CONSTANT_REQUIRED_FIELDS,
    INPUT_ALLOWED_FIELDS,
    INPUT_REQUIRED_FIELDS,
    MODEL_ALLOWED_FIELDS,
    MODEL_REQUIRED_FIELDS,
    PARAMETER_ALLOWED_FIELDS,
    PARAMETER_REQUIRED_FIELDS,
    STATE_ALLOWED_FIELDS,
    STATE_REQUIRED_FIELDS,
)
from .parser import validate_dynamics, validate_outputs
from .yaml_loader import load_yaml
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
        raw = load_yaml(file)
        validate_keys(
            raw, MODEL_ALLOWED_FIELDS, MODEL_REQUIRED_FIELDS, f"models@{path}"
        )

        for section_name, section in raw.items():
            if not isinstance(section, dict):
                raise TypeError(f"{section_name}: expected a mapping")

            if any(not isinstance(name, str) for name in section):
                raise TypeError(f"{section_name}: expected string keys")

        for name, state in raw.get("states", {}).items():
            validate_keys(
                state, STATE_ALLOWED_FIELDS, STATE_REQUIRED_FIELDS, f"state.{name}"
            )
            states[name] = State(shape=read_shape(state["shape"]))

        for name, input in raw.get("inputs", {}).items():
            validate_keys(
                input, INPUT_ALLOWED_FIELDS, INPUT_REQUIRED_FIELDS, f"input.{name}"
            )
            inputs[name] = Input(shape=read_shape(input["shape"]))

        for name, const in raw.get("constants", {}).items():
            validate_keys(
                const,
                CONSTANT_ALLOWED_FIELDS,
                CONSTANT_REQUIRED_FIELDS,
                f"constant.{name}",
            )
            shape = read_shape(const["shape"])
            constants[name] = Constant(
                shape=shape,
                value=read_value(const["value"], shape),
            )
        for name, parameter in raw.get("parameters", {}).items():
            validate_keys(
                parameter,
                PARAMETER_ALLOWED_FIELDS,
                PARAMETER_REQUIRED_FIELDS,
                f"parameter.{name}",
            )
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


def validate_keys(
    raw: object, allowed: frozenset[str], required: frozenset[str], context: str
) -> None:
    if type(raw) != dict:
        raise TypeError(
            f"{context}: Not entirely sure how we got here. Expected a mapping, "
            f"got {type(raw)}"
        )
    actual = raw.keys()
    if any(not isinstance(key, str) for key in actual):
        raise TypeError(f"{context}: expected string keys.")
    unknown = actual - allowed
    missing = required - actual
    if unknown or missing:
        raise ValueError(
            f"{context}: unknown fields: {sorted(unknown)}; missing fields: {sorted(missing)}"
        )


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
