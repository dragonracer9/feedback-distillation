import ast
from pathlib import Path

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

    NodeValidator().visit(tree)
    return errors


if __name__ == "__main__":  # debugging help
    path = Path("./conf.yaml")
    load_conf(path)
