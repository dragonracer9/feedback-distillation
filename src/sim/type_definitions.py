import ast
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

type NumericValue = float | NDArray[np.float64]
type Symbol = State | Input | Parameter | Constant
type Shape = tuple[int, ...]
type StateKey = tuple[str, str]
type Endpoint = tuple[str, str]
type Values = dict[str, NumericValue]
type InstanceValues = dict[str, Values]


@dataclass
class State:
    shape: Shape


@dataclass
class Input:
    shape: Shape


@dataclass
class Parameter:
    shape: Shape
    value: NumericValue | None = None


@dataclass
class Constant:
    shape: Shape
    value: NumericValue


@dataclass
class Function:
    num_args: int
    impl: Callable[..., Any]
    unary_elementwise: bool = False


@dataclass
class Model:
    states: dict[str, State]
    inputs: dict[str, Input]
    parameters: dict[str, Parameter]
    constants: dict[str, Constant]
    dynamics: dict[str, ast.expr]
    outputs: dict[str, tuple[ast.expr, Shape]]


@dataclass
class Experiment:
    models: dict[str, Model]
    experiment_params: InstanceValues
    initial_states: InstanceValues
    connections: dict[Endpoint, Endpoint]
    fixed_inputs: InstanceValues
    settings: SimSettings


@dataclass
class SimSettings:
    start: float
    stop: float
    sample_dt: float
    method: str
    rtol: float
    atol: float
