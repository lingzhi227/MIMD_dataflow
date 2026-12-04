"""Collect one audited simulator run of this example into record.json and generated/.

  python tools/hls_compile.py examples/residual/hls.cpp -o build/residual \\
      --partitions 2 --epochs 4 --bound 16 --batches examples/residual/inputs.json
  SINGULARITYENV_CS_TARGET=SDR $PRAGMA_CS_PYTHON build/residual/implementation/sdk.py build/residual
  python examples/residual/make_record.py build/residual

The record holds the typed graph, the placement, the routes as compiled, and the
values that every processing element received and produced in the simulator.
"""
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools"))
from bootstrap import configure

configure(HERE)
from validate import audit


def f32(words):
    return [struct.unpack("<f", struct.pack("<I", w))[0] for w in words]


def main(bundle):
    bundle = Path(bundle)
    checked = audit(bundle)
    read = lambda name: json.loads((bundle / name).read_text())
    schedule, results, sim = read("schedule.json"), read("results.json"), read("sim_stats.json")
    epochs = schedule["epochs"]
    nodes = []
    for n in schedule["nodes"]:
        history = f32(results["diagnostics"][n["id"]]["history"])
        size = len(history) // epochs
        nodes.append(dict(
            id=n["id"], op=n["op"], shape=n["shape"], inputs=n["inputs"], place=n["place"],
            planned_bytes=n["memory"]["planned_total"],
            values=[history[e * size : (e + 1) * size] for e in range(epochs)],
        ))
    # The SDK's layout tool chose the paths for the connections that the compiler
    # requested; they are read back from the compiled program.
    routes = []
    name = lambda port: port.split(":")[0].strip("/")
    for source, bus in read("plan.json")["data"]["buses"].items():
        for target, route in bus["routes"].items():
            points = route["wires"][0]["pts"]
            routes.append(dict(source=name(source), target=name(target),
                               input=int("_rx1" in target), color=points[0]["c"],
                               path=[[p["x"], p["y"]] for p in points]))
    out = HERE / "generated"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    for p in sorted(bundle.glob("*.csl")):
        shutil.copyfile(p, out / p.name)
    record = dict(
        scope="One run in the Cerebras SDK 2.10.1 simulator for the WSE-3. Not a physical wafer, not a performance measurement.",
        source_sha256=hashlib.sha256((HERE / "hls.cpp").read_bytes()).hexdigest(),
        generated_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())},
        partitions=schedule["matmul_partitions"], calls=epochs,
        fabric=[sim["fabric_x"], sim["fabric_y"]], audit=checked,
        inputs=read("batches.json"), outputs=results["cases"], nodes=nodes, routes=routes,
    )
    (HERE / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(checked), len(routes), "routes")


if __name__ == "__main__":
    main(sys.argv[1])
