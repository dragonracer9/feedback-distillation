import ast

from .type_definitions import Shape


def is_scalar(shape: Shape) -> bool:
    return shape == ()


def is_vec(shape: Shape) -> bool:
    return len(shape) == 1


def is_mat(shape: Shape) -> bool:
    return len(shape) == 2


def is_integer_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return type(node.value) is int

    if isinstance(node, ast.UnaryOp):
        return (
            isinstance(node.op, (ast.USub, ast.UAdd))
            and isinstance(node.operand, ast.Constant)
            and type(node.operand.value) is int
        )

    return False


def extract_integer_literal(node: ast.AST) -> int:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return int(node.value)

    if isinstance(node, ast.UnaryOp) and (
        isinstance(node.op, (ast.USub, ast.UAdd))
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) is int
    ):
        return (
            -int(node.operand.value)
            if isinstance(node.op, ast.USub)
            else int(node.operand.value)
        )

    raise ValueError("Expected an integer literal")
