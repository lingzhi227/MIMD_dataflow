"""Imports inside functions must resolve too; the profile runner reaches them late."""
import ast
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from bootstrap import configure

configure(ROOT)


class Imports(unittest.TestCase):
    def test_every_import_resolves_from_a_checkout(self):
        missing = []
        for folder in ("lib", "tools", "tests/support", "scripts"):
            for path in sorted((ROOT / folder).rglob("*.py")):
                for node in ast.walk(ast.parse(path.read_text())):
                    if isinstance(node, ast.Import):
                        names = [a.name for a in node.names]
                    elif isinstance(node, ast.ImportFrom) and not node.level:
                        names = [node.module]
                    else:
                        continue
                    for name in names:
                        top = name.split(".")[0]
                        # Part of the SDK's own Python, absent on a host without the SDK.
                        if top not in ("cerebras", "google") and importlib.util.find_spec(top) is None:
                            missing.append("%s: %s" % (path.relative_to(ROOT), name))
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
