"""Values from a configuration file must never be run as code (issue #34)."""

import ast
import pathlib

import nkululeko

PACKAGE = pathlib.Path(nkululeko.__file__).parent


def test_package_does_not_call_eval():
    calls = [
        f"{path.relative_to(PACKAGE)}:{node.lineno}"
        for path in sorted(PACKAGE.rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "eval"
    ]
    assert calls == [], "use Util.config_val_bool() or ast.literal_eval() instead"
