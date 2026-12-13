import numpy as np
from scipy.special import expit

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

MODEL_ALLOWED_FIELDS = frozenset(
    {
        "states",
        "inputs",
        "parameters",
        "constants",
        "dynamics",
        "outputs",
    }
)
MODEL_REQUIRED_FIELDS = frozenset()

STATE_ALLOWED_FIELDS = frozenset({"shape"})
STATE_REQUIRED_FIELDS = STATE_ALLOWED_FIELDS

INPUT_ALLOWED_FIELDS = frozenset({"shape"})
INPUT_REQUIRED_FIELDS = INPUT_ALLOWED_FIELDS

PARAMETER_ALLOWED_FIELDS = frozenset({"shape", "value"})
PARAMETER_REQUIRED_FIELDS = frozenset({"shape"})

CONSTANT_ALLOWED_FIELDS = frozenset({"shape", "value"})
CONSTANT_REQUIRED_FIELDS = CONSTANT_ALLOWED_FIELDS

EXPERIMENT_ALLOWED_FIELDS = frozenset(
    {
        "version",
        "shared",
        "systems",
        "connections",
        "simulation",
    }
)
EXPERIMENT_REQUIRED_FIELDS = frozenset({"systems", "simulation"})

INSTANCE_ALLOWED_FIELDS = frozenset(
    {
        "model",
        "parameters",
        "initial_state",
        "inputs",
    }
)
INSTANCE_REQUIRED_FIELDS = frozenset({"model"})

CONNECTION_ALLOWED_FIELDS = frozenset({"from", "to"})
CONNECTION_REQUIRED_FIELDS = CONNECTION_ALLOWED_FIELDS

SIMULATION_ALLOWED_FIELDS = frozenset(
    {
        "start",
        "stop",
        "sample_dt",
        "solver",
    }
)
SIMULATION_REQUIRED_FIELDS = SIMULATION_ALLOWED_FIELDS

SOLVER_ALLOWED_FIELDS = frozenset({"method", "rtol", "atol"})
SOLVER_REQUIRED_FIELDS = SOLVER_ALLOWED_FIELDS

REFERENCE_ALLOWED_FIELDS = frozenset({"ref"})
REFERENCE_REQUIRED_FIELDS = REFERENCE_ALLOWED_FIELDS
