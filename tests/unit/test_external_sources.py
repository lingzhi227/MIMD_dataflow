"""Files that are not distributed are assembled from recipes, checked by hash."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from bootstrap import configure

configure(ROOT)
import prepare_external as external
from source_tree import require

BASE = b"one\ntwo\nthree\n"
EDITS = [[0, 0, "zero\n"], [1, 2, "TWO\n"]]
RESULT = b"zero\none\nTWO\nthree\n"


def recipes(result=RESULT):
    digest = lambda b: hashlib.sha256(b).hexdigest()
    return dict(files={"x.csl": dict(source="origin", path="a/x.csl", source_sha256=digest(BASE), result_sha256=digest(result), edits=EDITS)})


class ExternalSources(unittest.TestCase):
    def test_assemble_and_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            read = {"origin": lambda path: BASE}
            self.assertEqual(external.prepare(recipes(), read, out), {"x.csl": "assembled"})
            self.assertEqual((out / "x.csl").read_bytes(), RESULT)
            self.assertEqual(external.prepare(recipes(), {}, out), {"x.csl": "present"})

    def test_nothing_is_written_from_another_version_or_without_a_source(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            for readers, status in (({}, "missing"), ({"origin": lambda path: BASE + b"four\n"}, "different version")):
                report = external.prepare(recipes(), readers, out)
                self.assertTrue(report["x.csl"].startswith(status))
                self.assertFalse((out / "x.csl").exists())

    def test_recipe_must_reproduce_the_recorded_file(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, "does not reproduce"):
                external.prepare(recipes(b"other"), {"origin": lambda path: BASE}, Path(td))
        with self.assertRaisesRegex(ValueError, "outside"):
            external.assemble(BASE, [[2, 9, ""]])

    def test_recipes_cover_exactly_the_assembled_sources(self):
        listed = json.loads((ROOT / "runtime/external/recipes.json").read_text())["files"]
        layout = json.loads((ROOT / "hls-layout.json").read_text())
        self.assertEqual(sorted("runtime/csl/" + n for n in listed), layout["assembled_sources"])
        ignored = (ROOT / ".gitignore").read_text().split("\n")
        for name, recipe in listed.items():
            self.assertIn("runtime/csl/" + name, ignored)
            path = ROOT / "runtime/csl" / name
            if path.is_file():
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), recipe["result_sha256"])
            else:
                with self.assertRaisesRegex(FileNotFoundError, "prepare_external"):
                    require(path)


if __name__ == "__main__":
    unittest.main()
