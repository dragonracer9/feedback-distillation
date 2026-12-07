import ast

from .definitions import ALLOWED_FUNCTIONS, Shape, Symbol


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


def exract_integer_literal(node: ast.AST) -> int | None:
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

    return None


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
                    f"Constant of type {type(node.value).__name__} at node {node.lineno}:{node.col_offset+1} unsupported"  # %% [markdown] does this identify the node?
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
                    f"Binary Op of type {type(node.op).__name__} at node {node.lineno}:{node.col_offset+1} is not supported"
                )
            self.visit(node.left)
            self.visit(node.right)

        def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
            if not type(node.op) in (ast.USub, ast.UAdd):
                errors.append(
                    f"Unary Op of type {type(node.op).__name__} at node {node.lineno}:{node.col_offset+1} unsupported"
                )
            self.visit(node.operand)

        def visit_Call(self, node: ast.Call) -> None:
            if not isinstance(node.func, ast.Name):
                error = f"Unknown function at {node.lineno}:{node.col_offset+1}. Bare function name expected."
                if isinstance(node.func, ast.Attribute):
                    error += "\nAttributes such as, for example, $np.sin$ are disallowed. Use raw function names instead."
                errors.append(error)

            assert isinstance(node.func, ast.Name)

            if not node.func.id in ALLOWED_FUNCTIONS:
                errors.append(
                    f"Unknown function of type {node.func.id} at {node.lineno}:{node.col_offset+1}."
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
                    f"Noninteger index {elt} at {elt.lineno}:{elt.col_offset} (unsupported even if mathematically possible)."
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


def is_scalar(shape: Shape) -> bool:
    return shape == ()


def is_vec(shape: Shape) -> bool:
    return len(shape) == 1


def is_mat(shape: Shape) -> bool:
    return len(shape) == 2


def arithmetic_shape(left: Shape, right: Shape) -> Shape:
    """
    Infer shape of arithmetic binary operation from left and right operands excluding matrix multiplication.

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
                f"Dot product of elements of two different vector spaces of dimensions {left}, {right} attempted"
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
    else:
        raise NotImplementedError(
            f"Shape inference not implemeented for {type(node).__name__}"
        )


if __name__ == "__main__":  # debugging help
    for source in ("velocity[0]", "velocity[0:2]", "A[0, 1]"):
        print(ast.dump(parse_expr(source), indent=2))
