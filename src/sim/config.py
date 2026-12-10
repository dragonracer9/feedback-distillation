import ast
from pathlib import Path

import numpy as np
import yaml

from .definitions import Constant, Input, Model, NumericValue, Parameter, State, Symbol
from .parser import validate_dynamics


def read_value(raw_value, shape: tuple) -> NumericValue:
    value = np.asarray(raw_value, dtype=np.float64)

    if value.shape != shape:
        raise ValueError(f"Expected input of shape {shape}, got {value.shape}.")

    return value.item() if shape == () else value


def read_config(path):

    states: dict[str, State] = {}
    inputs: dict[str, Input] = {}
    constants: dict[str, Constant] = {}
    parameters: dict[str, Parameter] = {}

    with open(path, "r") as file:
        raw = yaml.safe_load(file)

        for name, state in raw.get("states", {}).items():
            states[name] = State(shape=tuple(state["shape"]))

        for name, input in raw.get("inputs", {}).items():
            inputs[name] = Input(shape=tuple(input["shape"]))

        for name, const in raw.get("constants", {}).items():
            constants[name] = Constant(
                shape=tuple(const["shape"]),
                value=read_value(const["value"], tuple(const["shape"])),
            )
        for name, parameter in raw.get("parameters", {}).items():
            parameters[name] = Parameter(
                shape=tuple(parameter["shape"]),
                value=(
                    read_value(parameter["value"], tuple(parameter["shape"]))
                    if "value" in parameter
                    else None
                ),
            )
        dynamics = raw.get("dynamics", {})
    return states, inputs, constants, parameters, dynamics


def load_conf(path: Path) -> Model:
    states, inputs, constants, parameters, dynamics = read_config(path)
    symbols: dict[str, Symbol] = {}
    for symbol in (states, inputs, constants, parameters):
        duplicates = symbols.keys() & symbol.keys()
        if duplicates:
            raise ValueError(f"Duplicate items: {sorted(duplicates)}")
        symbols.update(symbol)

    equations = validate_dynamics(dynamics, states, symbols)
    return Model(
        states=states,
        inputs=inputs,
        parameters=parameters,
        constants=constants,
        dynamics=equations,
    )


if __name__ == "__main__":
    model = load_conf(Path("conf.yaml"))
    print(model.states["position"].shape)  # (3,)
    print(model.parameters["mass"].value)  # 1.0
    print(ast.dump(model.dynamics["velocity"]))  # force / mass AST
