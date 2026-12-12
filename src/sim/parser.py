import ast

from .definitions import ALLOWED_FUNCTIONS, UNARY_ELEMENTWISE_FUNCTIONS
from .helpers import (
    exract_integer_literal,
    is_integer_literal,
    is_mat,
    is_scalar,
    is_vec,
)
from .type_definitions import (
    Shape,
    State,
    Symbol,
)


def parse_expr(expr: str) -> ast.expr:
    return ast.parse(source=expr, mode="eval").body


def validate_tree(tree: ast.AST, symbols: dict[str, Symbol]):

    errors = []

    class NodeValidator(ast.NodeVisitor):

        def generic_visit(self, node: ast.AST) -> None:
            errors.append(f"Unknown expression of type {type(node)}.")

        def visit_Constant(self, node: ast.Constant) -> None:
            if not type(node.value) in (int, float, complex):
                errors.append(
                    f"Constant of type {type(node.value).__name__} at node {node.lineno}"
                    f":{node.col_offset+1} unsupported"  # %% [markdown] does this identify the node?
                )

        def visit_Name(self, node: ast.Name):
            if not node.id in symbols:
                errors.append(
                    f"Symbol {node.id} at {node.lineno}:{node.col_offset+1} was not declared."
                )

        def visit_Expr(self, node: ast.Expr):
            self.visit(node.value)

        def visit_BinOp(self, node: ast.BinOp):
            if not type(node.op) in (
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Div,
                ast.Pow,
                ast.MatMult,
            ):
                errors.append(
                    f"Binary Op of type {type(node.op).__name__} at node {node.lineno}"
                    f":{node.col_offset+1} is not supported"
                )
            self.visit(node.left)
            self.visit(node.right)

        def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
            if not type(node.op) in (ast.USub, ast.UAdd):
                errors.append(
                    f"Unary Op of type {type(node.op).__name__} at node {node.lineno}:"
                    f"{node.col_offset+1} unsupported"
                )
            self.visit(node.operand)

        def visit_Call(self, node: ast.Call) -> None:
            if not isinstance(node.func, ast.Name):
                error = (
                    f"Unknown function at {node.lineno}:{node.col_offset+1}. "
                    f"Bare function name expected."
                )
                if isinstance(node.func, ast.Attribute):
                    error += (
                        "\nAttributes such as, for example, $np.sin$ are disallowed. "
                        "Use raw function names instead."
                    )
                errors.append(error)
                return

            if not node.func.id in ALLOWED_FUNCTIONS:
                errors.append(
                    f"Unknown function of type {node.func.id} at {node.lineno}:{node.col_offset+1}."
                )
            elif len(node.args) != ALLOWED_FUNCTIONS[node.func.id]:
                errors.append(
                    f"{node.func.id} expects {ALLOWED_FUNCTIONS[node.func.id]} arguments, "
                    f"got {len(node.args)}"
                )
            if node.keywords:
                errors.append(f"{node.func.id} does not accept keyword arguments")

            for argument in node.args:
                self.visit(argument)

        def validate_selection(self, elt):
            if isinstance(elt, ast.Slice):
                for bound in (elt.upper, elt.lower):
                    if bound is not None and (not is_integer_literal(bound)):
                        errors.append(
                            f"Incorrect slice formatting for {elt} at {elt.lineno}:{elt.col_offset}."
                        )
                if elt.step is not None:
                    errors.append("Custom steps as of yet unsupported.")

            elif not is_integer_literal(elt):
                errors.append(
                    f"Noninteger index {elt} at {elt.lineno}:{elt.col_offset}"
                    f" (unsupported even if mathematically possible)."
                )

        def validate_subscript(self, node: ast.Subscript) -> None:
            slice = node.slice

            if isinstance(slice, ast.Tuple):
                if not slice.elts:
                    errors.append("An index tuple cannot be empty")
                    return

                for elt in slice.elts:
                    self.validate_selection(elt)

            else:
                self.validate_selection(slice)

        def visit_Subscript(self, node: ast.Subscript) -> None:
            self.visit(node.value)
            self.validate_subscript(node)

    NodeValidator().visit(tree)
    return errors


def arithmetic_shape(left: Shape, right: Shape) -> Shape:
    """
    Infer shape of arithmetic binary operation from left and right operands
    excluding matrix multiplication.

    > [!remark] for vector valued operands, an elementwise operation is presumed
    """
    if left == right:
        return left
    if left == ():
        return right
    if right == ():
        return left
    raise ArithmeticError(
        f"Incompatible shapes for arithmetic operation (l:{left}, r:{right})"
    )


def matmul_shape(left: Shape, right: Shape) -> Shape:
    if is_scalar(left) or is_scalar(right):
        raise ArithmeticError(f"@ requires vectors or matrices, got {left} and {right}")
    if is_vec(left) and is_vec(right):
        if left[0] == right[0]:
            return ()
        else:
            raise ArithmeticError(
                f"Dot product of elements of two different vector spaces of dimensions {left}"
                f", {right} attempted"
            )
    elif is_mat(left):
        if is_vec(right):
            if right[0] == left[1]:
                return (left[0],)
            else:
                raise ArithmeticError(
                    f"Incompatible Matrix-Vector multiplication with shapes {left} @ {right}."
                )
        elif is_mat(right):
            if left[1] == right[0]:
                return (left[0], right[1])
            else:
                raise ArithmeticError(
                    f"Incompatible Mat-Mat multiplication with shapes {left} @ {right}."
                )
        else:
            raise NotImplementedError(
                f"Attempted tensor multiplication with shapes {left} @ {right} not implemented."
            )
    elif is_mat(right):
        if is_vec(left):
            if left[0] == right[0]:
                return (right[1],)
            else:
                raise ArithmeticError(
                    f"Incompatible Matrix-Vector multiplication with shapes {left} @ {right}."
                )
        else:
            raise NotImplementedError(
                f"Attempted tensor multiplication with shapes {left} @ {right} not implemented."
            )
    else:
        raise NotImplementedError(
            f"Attempted tensor multiplication with shapes {left} @ {right} not implemented."
        )


def per_axis_shape(selection: ast.expr, length: int) -> Shape:

    if is_integer_literal(selection):
        if (index := exract_integer_literal(selection)) is None:
            raise ValueError("Not a valid integer slice.")
        if -length <= index < length:
            return ()
        else:
            raise IndexError(
                f"Slice index out of bounds at {selection.lineno}:{selection.col_offset+1}."
            )
    elif isinstance(selection, ast.Slice):
        upper = None
        if selection.upper is not None:
            upper = exract_integer_literal(selection.upper)
            if upper is None:
                raise ValueError("Slice upper bound must be an integer.")

        lower = None
        if selection.lower is not None:
            lower = exract_integer_literal(selection.lower)
            if lower is None:
                raise ValueError("Slice lower bound must be an integer.")
        start, stop, step = slice(lower, upper).indices(length)
        return (len(range(start, stop, step)),)
    else:
        raise IndexError("Unknown indexing type")


def subscript_shape(node: ast.Subscript, symbols: dict[str, Symbol]) -> Shape:
    value_shape = infer_shape(node.value, symbols)
    if not (is_vec(value_shape) or is_mat(value_shape)):
        raise IndexError(
            f"Indexing not supported for non-tensor types ({node.lineno}:{node.col_offset+1})"
        )
    selections = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]

    if not selections:
        raise IndexError("Empty index tuple")

    if len(selections) > len(value_shape):
        raise IndexError("Too many indices")

    result: Shape = ()

    for axis, selection in enumerate(selections):
        result += per_axis_shape(selection, value_shape[axis])

    return result + value_shape[len(selections) :]


def infer_call_shape(node: ast.Call, symbols: dict[str, Symbol]) -> Shape:
    assert isinstance(node.func, ast.Name)  # should never trigger, but silences Pyright
    if node.func.id in UNARY_ELEMENTWISE_FUNCTIONS:
        return infer_shape(
            node.args[0], symbols
        )  # Assuming the ast has been validated before
    elif node.func.id == "transpose":
        shape = infer_shape(node.args[0], symbols)
        return shape[::-1]
    elif node.func.id == "atan2":
        left = infer_shape(node.args[0], symbols)
        right = infer_shape(node.args[1], symbols)
        return arithmetic_shape(left, right)
    elif node.func.id == "clip":
        value = infer_shape(node.args[0], symbols)
        lower = infer_shape(node.args[1], symbols)
        upper = infer_shape(node.args[2], symbols)
        return arithmetic_shape(arithmetic_shape(value, lower), upper)
    elif node.func.id == "dot":
        left = infer_shape(node.args[0], symbols)
        right = infer_shape(node.args[1], symbols)
        if is_vec(left) and is_vec(right) and left == right:
            return ()
        else:
            raise ArithmeticError(
                f"Left and right arguments of dot product must be vectors of same dimension,"
                f" got <{left},{right}>"
            )
    elif node.func.id == "cross":
        left = infer_shape(node.args[0], symbols)
        right = infer_shape(node.args[1], symbols)
        if left == right == (3,):
            return left
        else:
            raise ArithmeticError(
                f"Left and right arguments of cross product must be vectors of same dimension "
                f"(3), got {left}x{right}"
            )
    elif node.func.id in ("sum", "min", "max", "norm_l1", "norm_l2"):
        shape = infer_shape(node.args[0], symbols)
        if not is_vec(shape):
            raise ArithmeticError("Expected a vector")
        if node.func.id in ("min", "max") and shape[0] == 0:
            raise ArithmeticError(f"{node.func.id} requires a nonempty vector")
        return ()

    elif node.func.id == "tr":
        shape = infer_shape(node.args[0], symbols)
        if is_mat(shape) and shape[0] != 0 and shape[0] == shape[1]:
            return ()
        else:
            raise ValueError(
                f"Trace requires non-empy, square matrix, got shape {shape}."
            )
    elif node.func.id == "solve":
        mat_shape = infer_shape(node.args[0], symbols)
        rhs_shape = infer_shape(node.args[1], symbols)
        if not is_mat(mat_shape):
            raise ValueError("First argument of solve must be a matrix")

        if mat_shape[0] != mat_shape[1]:
            raise ValueError("First argument of solve must be square")

        if not (is_vec(rhs_shape) or is_mat(rhs_shape)):
            raise ValueError("Second argument must be a vector or matrix")

        if mat_shape[0] == rhs_shape[0]:
            return rhs_shape
        else:
            raise ArithmeticError(
                f"Unsolvable linear system at {node.lineno}:{node.col_offset+1}. "
                f"Incompatible shapes: {mat_shape}, {rhs_shape}."
            )

    else:
        raise NotImplementedError("not implemented yet")


def infer_shape(node: ast.AST, symbols: dict[str, Symbol]) -> Shape:
    if isinstance(node, ast.Constant):
        return ()
    elif isinstance(node, ast.Name):
        return symbols[node.id].shape
    elif isinstance(node, ast.UnaryOp):
        return infer_shape(node.operand, symbols)
    elif isinstance(node, ast.BinOp):
        lshape = infer_shape(node.left, symbols)
        rshape = infer_shape(node.right, symbols)
        if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            return arithmetic_shape(lshape, rshape)
        elif isinstance(node.op, ast.MatMult):
            return matmul_shape(lshape, rshape)
        else:
            raise NotImplementedError(f"Shape inference for {type(node.op).__name__}")
    elif isinstance(node, ast.Subscript):
        return subscript_shape(node, symbols)
    elif isinstance(node, ast.Call):
        return infer_call_shape(node, symbols)
    else:
        raise NotImplementedError(
            f"Shape inference not implemeented for {type(node).__name__}"
        )


def validate_dynamics(
    dynamics: dict[str, str],
    states: dict[str, State],
    symbols: dict[str, Symbol],
) -> dict[str, ast.expr]:
    missing = states.keys() - dynamics.keys()
    extra = dynamics.keys() - states.keys()

    if missing or extra:
        raise ValueError(
            f"Missing dynamics: {sorted(missing)}; " f"unknown states: {sorted(extra)}"
        )

    equations = {}

    for state, derivative in dynamics.items():
        tree = parse_expr(derivative)
        if errors := validate_tree(tree, symbols):
            raise ValueError(f"Invalid dynamics for {state!r}: " + "; ".join(errors))
        if (shape := infer_shape(tree, symbols)) != states[state].shape:
            raise ValueError(
                f"Dynamics for {state!r}: "
                f"expected shape {states[state].shape}, got {shape}"
            )
        equations[state] = tree
    return equations


def validate_outputs(
    outputs: dict[str, str], symbols: dict[str, Symbol]
) -> dict[str, tuple[ast.expr, Shape]]:
    equations = {}

    for output, expression in outputs.items():
        tree = parse_expr(expression)
        if errors := validate_tree(tree, symbols):
            raise ValueError(
                f"Invalid output equations for {output!r}: " + "; ".join(errors)
            )
        shape = infer_shape(tree, symbols)
        equations[output] = (tree, shape)
    return equations


if __name__ == "__main__":  # debugging help
    for source in ("velocity[0]", "velocity[0:2]", "A[0, 1]"):
        print(ast.dump(parse_expr(source), indent=2))
