"""Assemble the runtime files whose base text may not be redistributed.

Seven files under `runtime/csl/` are our modifications of sources that this
repository does not contain: one file of the Cerebras SDK's own library, and six
files of a public repository that has no license. `runtime/external/recipes.json`
holds, for each file, where the original is, its SHA-256, our edits as line
ranges with replacement text, and the SHA-256 of the result. This tool reads the
original from your own copy, checks it, applies the edits and checks the result.

  python tools/prepare_external.py --list
  python tools/prepare_external.py --sdk-image /path/to/sdk-2.10.1.sif
  python tools/prepare_external.py --sdk-libs /path/to/csl-libs
  python tools/prepare_external.py --matrix-algorithms /path/to/clone
  python tools/prepare_external.py --fetch-matrix-algorithms

The assembled files are ignored by Git. Please do not commit them.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "runtime/external/recipes.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def assemble(original, edits):
    """Apply (start, end, text) line replacements, given in ascending order."""
    lines = original.decode().splitlines(keepends=True)
    out, position = [], 0
    for start, end, text in edits:
        if not position <= start <= end <= len(lines):
            raise ValueError("edit outside the original file")
        out += lines[position:start] + [text]
        position = end
    return "".join(out + lines[position:]).encode()


def read_sdk(path, libs=None, image=None):
    if libs:
        return (Path(libs) / path).read_bytes()
    command = 'f=$(find / -path "*/csl-libs/%s" -not -path "/proc/*" 2>/dev/null | head -n 1); cat "$f"' % path
    runtime = os.environ.get("PRAGMA_CONTAINER", "singularity")
    return subprocess.run(
        [runtime, "exec", str(image), "sh", "-c", command],
        check=True,
        stdout=subprocess.PIPE,
    ).stdout


def prepare(recipes, readers, destination=ROOT / "runtime/csl"):
    """Return {file: status}; a file is written only if both hashes agree."""
    report = {}
    for name, recipe in recipes["files"].items():
        target = destination / name
        if target.is_file() and digest(target.read_bytes()) == recipe["result_sha256"]:
            report[name] = "present"
            continue
        reader = readers.get(recipe["source"])
        if reader is None:
            report[name] = "missing: give the source " + recipe["source"]
            continue
        original = reader(recipe["path"])
        if digest(original) != recipe["source_sha256"]:
            report[name] = "different version: " + recipe["path"]
            continue
        result = assemble(original, recipe["edits"])
        if digest(result) != recipe["result_sha256"]:
            raise ValueError("recipe does not reproduce the recorded file: " + name)
        target.write_bytes(result)
        report[name] = "assembled"
    return report


def fetch(source, destination):
    if not destination.is_dir():
        subprocess.run(["git", "clone", "--quiet", source["repository"], str(destination)], check=True)
    subprocess.run(["git", "-C", str(destination), "checkout", "--quiet", source["commit"]], check=True)
    return destination


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="show the recipes and what is present")
    p.add_argument("--sdk-libs", type=Path, help="csl-libs directory copied out of your SDK image")
    p.add_argument("--sdk-image", type=Path, default=os.environ.get("PRAGMA_SDK_IMAGE"), help="SDK image (default: PRAGMA_SDK_IMAGE)")
    p.add_argument("--matrix-algorithms", type=Path, help="clone of the matrix algorithms repository")
    p.add_argument("--fetch-matrix-algorithms", action="store_true", help="clone it from GitHub into build/external")
    a = p.parse_args()
    recipes = json.loads(RECIPES.read_text())
    readers = {}
    if not a.list:
        if a.sdk_libs or a.sdk_image:
            readers["sdk"] = lambda path: read_sdk(path, a.sdk_libs, a.sdk_image)
        clone = a.matrix_algorithms
        if a.fetch_matrix_algorithms:
            clone = fetch(recipes["sources"]["matrix_algorithms"], ROOT / "build/external/matrix-algorithms")
        if clone:
            readers["matrix_algorithms"] = lambda path: (clone / path).read_bytes()
    report = prepare(recipes, readers)
    for name, status in report.items():
        print("%-20s %-18s %s" % (name, recipes["files"][name]["source"], status))
    return 0 if a.list or all(s in ("present", "assembled") for s in report.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
