"""Measure the SDK half-precision square root and exponential for every finite input.

Eight PEs call `math.sqrt_f16` on all nonnegative finite binary16 values and
`math.exp_f16` on all finite binary16 values, in the SDK simulator. The results are
compared with `runtime/measured/`, or written there with --write.

  $PRAGMA_CS_PYTHON tools/measure_sdk_math.py --work build/measure-math

Run it with the SDK's own Python. It imports nothing from this repository and
uses only the public interface of `<math>`.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

PES, LENGTH, FINITE = 8, 3968, 0x7C00  # 8 * 3968 = 31,744 encodings per call

LAYOUT = """const memcpy = @import_module("<memcpy/get_params>", .{ .width = 8, .height = 1 });
layout {
  @set_rectangle(8, 1);
  for (@range(i16, 8)) |x| {
    @set_tile_code(x, 0, "pe.csl", .{ .memcpy_params = memcpy.get_params(x) });
  }
  @export_name("input", [*]f16, true);
  @export_name("value", [*]f16, true);
  @export_name("calls", [*]u16, true);
  @export_name("square_root", fn() void);
  @export_name("exponential", fn() void);
}
"""
PE = """param memcpy_params;
const sys = @import_module("<memcpy/memcpy>", memcpy_params);
const math = @import_module("<math>");
const length: i16 = 3968;
var input = @zeros([length]f16);
var value = @zeros([length]f16);
var calls = @zeros([1]u16);
var input_ptr: [*]f16 = &input;
var value_ptr: [*]f16 = &value;
var calls_ptr: [*]u16 = &calls;
fn square_root() void {
  for (@range(i16, length)) |i| { value[i] = math.sqrt_f16(input[i]); }
  calls[0] += 1;
  sys.unblock_cmd_stream();
}
fn exponential() void {
  for (@range(i16, length)) |i| { value[i] = math.exp_f16(input[i]); }
  calls[0] += 1;
  sys.unblock_cmd_stream();
}
comptime {
  @export_symbol(input_ptr, "input");
  @export_symbol(value_ptr, "value");
  @export_symbol(calls_ptr, "calls");
  @export_symbol(square_root);
  @export_symbol(exponential);
}
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True, help="new directory for the program and the record")
    p.add_argument("--tables", type=Path, default=Path(__file__).resolve().parents[1] / "runtime/measured")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--write", action="store_true", help="write the tables instead of comparing")
    a = p.parse_args()

    import numpy as np
    from cerebras.sdk.runtime.sdkruntimepybind import (
        MemcpyDataType, MemcpyOrder, SdkRuntime, SdkTarget, SimfabConfig, get_platform,
    )

    tables = a.tables.resolve()
    a.work.mkdir(parents=True)
    (a.work / "layout.csl").write_text(LAYOUT)
    (a.work / "pe.csl").write_text(PE)
    started = time.time()
    subprocess.run(
        ["cslc", "layout.csl", "--arch=wse3", "--fabric-dims=15,3", "--fabric-offsets=4,1",
         "-o=out", "--memcpy", "--channels=1"],
        cwd=a.work, check=True)
    config = SimfabConfig(suppress_trace=True, num_threads=a.threads, dump_core=False)
    runner = SdkRuntime(str(a.work / "out"), get_platform(None, config, SdkTarget.WSE3))
    ids = {n: runner.get_id(n) for n in ("input", "value", "calls")}
    runner.load()
    runner.run()
    options = dict(streaming=False, data_type=MemcpyDataType.MEMCPY_16BIT,
                   order=MemcpyOrder.ROW_MAJOR, nonblock=False)

    def call(function, words):
        runner.memcpy_h2d(ids["input"], words.astype(np.uint32), 0, 0, PES, 1, LENGTH, **options)
        runner.launch(function, nonblock=False)
        back = np.zeros(PES * LENGTH, np.uint32)
        runner.memcpy_d2h(back, ids["input"], 0, 0, PES, 1, LENGTH, **options)
        assert np.array_equal(back & 0xFFFF, words), "input changed or transfer failed"
        out = np.zeros(PES * LENGTH, np.uint32)
        runner.memcpy_d2h(out, ids["value"], 0, 0, PES, 1, LENGTH, **options)
        return (out & 0xFFFF).astype("<u2")

    positive = np.arange(FINITE, dtype=np.uint32)
    try:
        root = call("square_root", positive)
        again = call("square_root", positive[::-1])[::-1]
        exp = np.concatenate([call("exponential", positive), call("exponential", positive | 0x8000)])
        counts = np.zeros(PES, np.uint32)
        runner.memcpy_d2h(counts, ids["calls"], 0, 0, PES, 1, 1, **options)
    finally:
        runner.stop()
    assert np.array_equal(root, again), "result depends on the order of calls"
    assert np.all((counts & 0xFFFF) == 4), "every PE ran four calls"

    record = dict(sdk_target="WSE3 simulator", pes=PES, sqrt_inputs=FINITE, exp_inputs=2 * FINITE,
                  seconds=round(time.time() - started, 1), files={})
    equal = True
    for name, data in (("sqrt_f16.bin", root.tobytes()), ("exp_f16.bin", exp.tobytes())):
        if a.write:
            tables.mkdir(parents=True, exist_ok=True)
            (tables / name).write_bytes(data)
        same = (tables / name).read_bytes() == data
        equal &= same
        record["files"][name] = dict(sha256=sha(data), equal_to_table=same)
    record["passed"] = equal
    (a.work / "record.json").write_text(json.dumps(record, indent=2) + "\n")
    shutil.copyfile(__file__, a.work / "driver.py")
    print(json.dumps(record, indent=2))
    return 0 if equal else 1


if __name__ == "__main__":
    sys.exit(main())
