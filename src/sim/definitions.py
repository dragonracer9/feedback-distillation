import numpy as np
from scipy.special import expit

from .type_definitions import Function

FUNCTIONS: dict[str, Function] = {
    "sqrt": Function(num_args=1, impl=np.sqrt),
    "sin": Function(num_args=1, impl=np.sin),
    "cos": Function(num_args=1, impl=np.cos),
    "tan": Function(num_args=1, impl=np.tan),
    "asin": Function(num_args=1, impl=np.arcsin),
    "acos": Function(num_args=1, impl=np.arccos),
    "atan": Function(num_args=1, impl=np.arctan),
    "atan2": Function(num_args=2, impl=np.arctan2),
    "sinh": Function(num_args=1, impl=np.sinh),
    "cosh": Function(num_args=1, impl=np.cosh),
    "tanh": Function(num_args=1, impl=np.tanh),
    "asinh": Function(num_args=1, impl=np.arcsinh),
    "acosh": Function(num_args=1, impl=np.arccosh),
    "atanh": Function(num_args=1, impl=np.arctanh),
    "exp": Function(num_args=1, impl=np.exp),
    "log": Function(num_args=1, impl=np.log),
    "sigmoid": Function(num_args=1, impl=expit),
    "abs": Function(num_args=1, impl=np.abs),
    "sign": Function(num_args=1, impl=np.sign),
    "min": Function(num_args=1, impl=np.min),
    "max": Function(num_args=1, impl=np.max),
    "clip": Function(num_args=3, impl=np.clip),
    "transpose": Function(num_args=1, impl=np.transpose),
    "tr": Function(num_args=1, impl=np.trace),
    "dot": Function(num_args=2, impl=np.dot),
    "cross": Function(num_args=2, impl=np.cross),
    "norm_l1": Function(num_args=1, impl=lambda x: np.linalg.norm(x, ord=1)),
    "norm_l2": Function(num_args=1, impl=lambda x: np.linalg.norm(x, ord=2)),
    "sum": Function(num_args=1, impl=np.sum),
    "solve": Function(num_args=2, impl=np.linalg.solve),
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
