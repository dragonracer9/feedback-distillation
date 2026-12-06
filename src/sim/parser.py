import ast
from pathlib import Path

from numpy import isin
from scipy.integrate._ivp.rk import validate_max_step

from .config import read_config
from .definitions import ALLOWED_FUNCTIONS, Symbol


def load_conf(path: Path):
    states, inputs, constants, parameters = read_config(path)

    symbols: dict[str, Symbol] = {}

    for symbol in (states, inputs, constants, parameters):
        duplicates = symbols.keys() & symbol.keys()
        if duplicates:
            raise ValueError(f"Duplicate items: {sorted(duplicates)}")
        symbols.update(symbol)

    tree = parse_expr("-2 * gravity / length * sin(theta)")  # placeholder
    return validate_tree(tree, symbols)


def parse_expr(expr: str) -> ast.expr:
    return ast.parse(source=expr, mode="eval").body


def validate_tree(tree: ast.AST, symbols: dict[str, Symbol]):

    errors = []

    class NodeValidator(ast.NodeVisitor):

        def is_integer_literal_helper(self, node: ast.AST) -> bool:
            if isinstance(node, ast.Constant):
                return type(node.value) is int

            if isinstance(node, ast.UnaryOp):
                return (
                    isinstance(node.op, (ast.USub, ast.UAdd))
                    and isinstance(node.operand, ast.Constant)
                    and type(node.operand.value) is int
                )

            return False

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
                    if bound is not None and (
                        not self.is_integer_literal_helper(bound)
                    ):
                        errors.append(
                            f"Incorrect slice formatting for {elt} at {elt.lineno}:{elt.col_offset}."
                        )
                if elt.step is not None:
                    errors.append("Custom steps as of yet unsupported.")

            elif not self.is_integer_literal_helper(elt):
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


if __name__ == "__main__":  # debugging help
    path = Path("./conf.yaml")
    load_conf(path)
    for source in ("velocity[0]", "velocity[0:2]", "A[0, 1]"):
        print(ast.dump(parse_expr(source), indent=2))
