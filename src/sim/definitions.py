import ast
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit

type NumericValue = float | NDArray[np.float64]

ALLOWED_FUNCTIONS = {
    "sqrt": 1,
    "sin": 1,
    "cos": 1,
    "tan": 1,
    "asin": 1,
    "acos": 1,
    "atan": 1,
    "atan2": 2,
    "sinh": 1,
    "cosh": 1,
    "tanh": 1,
    "asinh": 1,
    "acosh": 1,
    "atanh": 1,
    "exp": 1,
    "log": 1,
    "sigmoid": 1,
    "abs": 1,
    "sign": 1,
    "min": 1,
    "max": 1,
    "clip": 3,
    "transpose": 1,
    "tr": 1,
    "dot": 2,
    "cross": 2,
    "norm_l1": 1,
    "norm_l2": 1,
    "sum": 1,
    "solve": 2,
}

UNARY_ELEMENTWISE_FUNCTIONS = (
    "sqrt",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "acosh",
    "atanh",
    "exp",
    "log",
    "sigmoid",
    "abs",
    "sign",
)


FUNCTION_IMPLEMENTATIONS = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "asin": np.arcsin,
    "acos": np.arccos,
    "atan": np.arctan,
    "atan2": np.arctan2,
    "sqrt": np.sqrt,
    "exp": np.exp,
    "log": np.log,
    "abs": np.abs,
    "sign": np.sign,
    "clip": np.clip,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "asinh": np.arcsinh,
    "acosh": np.arccosh,
    "atanh": np.arctanh,
    "sigmoid": expit,
    "transpose": np.transpose,
    "tr": np.trace,
    "dot": np.dot,
    "cross": np.cross,
    "sum": np.sum,
    "min": np.min,
    "max": np.max,
    "solve": np.linalg.solve,
    "norm_l1": lambda x: np.linalg.norm(x, ord=1),
    "norm_l2": lambda x: np.linalg.norm(x, ord=2),
}


@dataclass
class State:
    shape: tuple[int, ...]


@dataclass
class Input:
    shape: tuple[int, ...]


@dataclass
class Parameter:
    shape: tuple[int, ...]
    value: NumericValue | None = None


@dataclass
class Constant:
    shape: tuple[int, ...]
    value: NumericValue


@dataclass
class Model:
    states: dict[str, State]
    inputs: dict[str, Input]
    parameters: dict[str, Parameter]
    constants: dict[str, Constant]
    dynamics: dict[str, ast.expr]
    outputs: dict[str, tuple[ast.expr, Shape]]


type Symbol = State | Input | Parameter | Constant

type Shape = tuple[int, ...]
