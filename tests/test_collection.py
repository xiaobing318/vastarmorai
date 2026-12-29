import ast
from pathlib import Path
import re

import pytest


def test_collected_modules_match_their_source_files(request: pytest.FixtureRequest) -> None:
    for item in request.session.items:
        assert Path(item.module.__file__).resolve() == Path(item.path).resolve(), item.nodeid


def _test_imports(source: str):
    # Skip files where test names only occur in function declarations.
    if not re.search(r"(?<!def )\btest_\w+", source):
        return
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
            if node.level or "tests" in names[0].split("."):
                names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif (isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant)
              and isinstance(node.args[0].value, str)
              and getattr(node.func, "id", getattr(node.func, "attr", "")) in ("__import__", "import_module")):
            names = [node.args[0].value]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Subprocess programs can depend on collected modules even under isolated Python.
            names = re.findall(r"\b(?:import|from)\s+([.\w]*\btest_\w+)", node.value)
        else:
            continue
        for name in names:
            if any(part.startswith("test_") for part in name.split(".")):
                yield node.lineno, name


def test_no_imports_from_collected_test_modules():
    project = Path(__file__).resolve().parents[1]
    directories = [project / "tests", *project.glob("src/vastarmorai-mcp-*/tests")]
    problems = [
        f"{path.relative_to(project)}:{line} imports {name}"
        for directory in directories
        for path in sorted(directory.rglob("*.py"))
        for line, name in _test_imports(path.read_text(encoding="utf-8"))
    ]
    assert not problems, "Move shared helpers out of test modules.\n" + "\n".join(problems)
