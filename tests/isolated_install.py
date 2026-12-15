"""Isolate installation-wide WebSearch settings for source process tests."""
from pathlib import Path
import shutil


def isolated_websearch_path(root: Path) -> str:
    """Return the test PYTHONPATH. The caller owns the temporary installation."""
    # Settings and their recovery journal belong to the WebSearch installation,
    # independently of the supervisor's per-configuration state directory.
    relative = Path("src/vastarmorai-mcp-websearch")
    project = Path(__file__).resolve().parents[1] / relative
    staged = root.resolve() / relative
    package = Path("src/vastarmorai_mcp_websearch")
    shutil.copytree(project / package, staged / package, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(project / "vastarmorai-mcp-websearch.schema.json", staged / "vastarmorai-mcp-websearch.schema.json")
    return str(staged / "src")
