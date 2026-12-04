"""Recorded SDK results stay inspectable with the current compiler."""


from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_bootstrap_root = next(p for p in _BootstrapPath(__file__).resolve().parents if (p / "hls-layout.json").is_file())
_bootstrap_sys.path.insert(0, str(_bootstrap_root / "tools"))
from bootstrap import configure, repository_root
configure(_bootstrap_root)


import copy, json, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch

ROOT = repository_root(__file__)
sys.path.insert(0, str(ROOT / "lib"))
from compile import build
from frozen_inspection import completed


class FrozenInspection(unittest.TestCase):
    def test_recorded_run_passes_the_frozen_audit_and_corruption_fails(self):
        """Audit the simulator results of 2026-09-07 with a bundle built now.

        The bundle freezes the compiler that made it; the inspection may only use
        that frozen copy, which the patched live planner would otherwise betray.
        """
        record = ROOT / "tests/fixtures/history/run-20260907T090013451671Z"
        results = json.loads((record / "results.json").read_text())
        options = json.loads((record / "build-configuration.json").read_text())
        with tempfile.TemporaryDirectory() as td:
            root = build(
                ROOT
                / "benchmarks/inference/waferllm/feed_forward_64x64x256_8x8_all_blocked_counters/hls.cpp",
                Path(td) / "bundle",
                epochs=options["epochs"],
                bound=options["input_bound"],
                batches=json.loads((record / "batches.json").read_text()),
                instrumentation=options["instrumentation"],
            )
            with patch(
                "mesh_feed_forward.plan",
                side_effect=AssertionError("must use frozen planner"),
            ):
                report = completed(root, results)
            self.assertTrue(report["passed"])
            self.assertEqual(report["epochs"], 8)
            bad = copy.deepcopy(results)
            bad["diagnostics"][6]["rms_progress"][0][0][1] = 1
            with self.assertRaisesRegex(
                ValueError, "frozen completed-call inspection failed"
            ):
                completed(root, bad)


if __name__ == "__main__":
    unittest.main()
