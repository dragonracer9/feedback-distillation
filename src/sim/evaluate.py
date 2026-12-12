import ast

import numpy as np

from .definitions import FUNCTION_IMPLEMENTATIONS
from .helpers import exract_integer_literal, is_integer_literal
from .type_definitions import NumericValue


def evaluate_call(node: ast.Call, values: dict[str, NumericValue]) -> NumericValue:
    if not isinstance(node.func, ast.Name):
        raise TypeError("Expected a bare function name")

    implementation = FUNCTION_IMPLEMENTATIONS.get(node.func.id)
    if implementation is None:
        raise NotImplementedError(f"Evaluation of {node.func.id!r}")

    arguments = [evaluate(argument, values) for argument in node.args]
    result = implementation(*arguments)

    array = np.asarray(result, dtype=np.float64)
    return float(array.item()) if array.ndim == 0 else array


def evaluate(node: ast.expr, values: dict[str, NumericValue]) -> NumericValue:
    if isinstance(node, ast.Constant):
        if type(node.value) is int or type(node.value) is float:
            return float(node.value)
        raise TypeError("Expected a real numeric literal")
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, ast.UnaryOp):
        operand = evaluate(node.operand, values)
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return operand
    if isinstance(node, ast.BinOp):
        left = evaluate(node.left, values)
        right = evaluate(node.right, values)

        match type(node.op):
            case ast.Add:
                return left + right
            case ast.Sub:
                return left - right
            case ast.Mult:
                return left * right
            case ast.Div:
                return left / right
            case ast.Pow:
                return left**right
            case ast.MatMult:
                if not isinstance(left, np.ndarray) or not isinstance(
                    right, np.ndarray
                ):
                    raise TypeError("@ requires array operands")
                return left @ right
    if isinstance(node, ast.Call):
        return evaluate_call(node, values)
    if isinstance(node, ast.Subscript):
        array = evaluate(node.value, values)
        if not isinstance(array, np.ndarray):
            raise TypeError("Indexing requires an array")

        result = array[evaluate_index(node.slice)]
        normalized = np.asarray(result, dtype=np.float64)
        return float(normalized.item()) if normalized.ndim == 0 else normalized

    raise NotImplementedError(
        f"Evaluation for {type(node).__name__} is not implemented"
    )


def evaluate_selection(selection: ast.expr) -> int | slice:
    if is_integer_literal(selection):
        return exract_integer_literal(selection)
    elif isinstance(selection, ast.Slice):
        lower = (
            exract_integer_literal(selection.lower)
            if selection.lower is not None
            else None
        )
        upper = (
            exract_integer_literal(selection.upper)
            if selection.upper is not None
            else None
        )
        return slice(lower, upper)
    else:
        raise IndexError("Unknown indexing type")


def evaluate_index(
    node: ast.expr,
) -> int | slice | tuple[int | slice, ...]:
    if isinstance(node, ast.Tuple):
        return tuple(evaluate_selection(item) for item in node.elts)

    return evaluate_selection(node)
