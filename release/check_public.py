"""Check that the tracked files may be published. Run it before every push.

It fails on a byte-identical copy of a file that may not be redistributed, on a
CSL file that shares long passages with your own SDK installation (with --sdk-libs),
on key-like strings, and on local paths outside recorded evidence.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
KEYS = re.compile(
    rb"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{20,}"
    rb"|\bsk-[A-Za-z0-9_-]{20,}|\bhf_[A-Za-z0-9]{20,}|\bxox[abprs]-[A-Za-z0-9-]{10,}"
    rb"|\bcsk-[a-z0-9]{20,}|\bAIza[\w-]{35}|-----BEGIN [A-Z ]*PRIVATE KEY"
    rb"|[a-z]{3,8}://[^\s/:@\"']{1,40}:[^\s/@\"']{3,}@"
)
LOCAL = re.compile(rb"/(?:Users|home)/[a-z]\w+/|\b(?:10|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}(?:\.\d{1,3})?\b:\d+")
EVIDENCE = ("validation/evidence/", "tests/fixtures/", "docs/research/evidence/", "third_party/sources/")
WORDS = re.compile(rb"\w+")


def windows(data, size=24):
    words = WORDS.findall(data)
    return {hash(tuple(words[i : i + size])) for i in range(len(words) - size + 1)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sdk-libs", type=Path, help="csl-libs directory of your SDK, for the passage comparison")
    a = p.parse_args()
    forbidden = {h: origin for origin, hashes in json.loads((ROOT / "release/not-redistributable.json").read_text()).items() for h in hashes}
    tracked = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True).stdout.decode().split("\0")
    files = [f for f in tracked if f and (ROOT / f).is_file()]
    problems = []
    sdk = set()
    if a.sdk_libs:
        public = set()
        for f in files:
            if f.startswith("third_party/sources/"):
                public |= windows((ROOT / f).read_bytes())
        for f in a.sdk_libs.rglob("*.csl"):
            sdk |= windows(f.read_bytes()) - public
    for f in files:
        data = (ROOT / f).read_bytes()
        origin = forbidden.get(hashlib.sha256(data).hexdigest())
        if origin:
            problems.append((f, "copy of: " + origin))
        if sdk and len(windows(data) & sdk) > 0:
            problems.append((f, "shares a passage of 24 words or more with the SDK library"))
        if f != "release/check_public.py" and KEYS.search(data):
            problems.append((f, "key-like string"))
        if not f.startswith(EVIDENCE) and f != "release/check_public.py" and LOCAL.search(data):
            problems.append((f, "local path or address"))
    for f, why in problems:
        print(f + ": " + why)
    print("%d files checked, %d problems" % (len(files), len(problems)))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
