"""Every prompt in `prompts.py` is imported by a stage that sends it; a prompt nothing sends is deleted."""

import ast
import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
PROMPTS_FILE = SRC / "prompts" / "prompts.py"


def _prompt_names():
    tree = ast.parse(PROMPTS_FILE.read_text(encoding="utf-8"))
    return [node.targets[0].id for node in tree.body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)]


def _imports_of(name):
    importer = re.compile(rf"from prompts\.prompts import[^\n]*\b{name}\b|^\s+{name},?\s*$", re.M)
    return [path for path in SRC.rglob("*.py")
            if path != PROMPTS_FILE and importer.search(path.read_text(encoding="utf-8"))]


def test_prompts_file_holds_prompts():
    assert len(_prompt_names()) >= 7


def test_every_prompt_is_imported_by_a_stage():
    unused = [name for name in _prompt_names() if not _imports_of(name)]
    assert unused == []
