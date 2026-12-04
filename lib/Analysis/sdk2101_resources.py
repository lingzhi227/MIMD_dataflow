"""Fabric identifiers that the host-transfer library of SDK 2.10.1 needs.

A program that imports `<memcpy/get_params>` with its defaults must leave these
identifiers alone. The list combines the reservation tables in the comments of the
public Cerebras/csl-examples repository with identifiers that the SDK compiler
rejected in our own slot probes (docs/contracts/RESIDENT-SOLVER-RESOURCES.md), and
is conservative. It is a collision check for these layouts, not an allocator.
"""

import copy
from frontend import check

CONTRACT = dict(
    sdk="2.10.1",
    target="WSE3",
    colors=[20, 21, 22, 23],
    input_queues=[0, 1],
    output_queues=[0, 1],
    local_tasks=[21, 24, 27, 28, 30],
    control_tasks=[33, 34, 35, 36, 37, 40],
    scope="Default host transfer on WSE3, default context. Hardware identifier ranges remain compiler-checked.",
)


def check_default_memcpy(application):
    for kind in (
        "colors",
        "input_queues",
        "output_queues",
        "local_tasks",
        "control_tasks",
    ):
        values = application.get(kind, [])
        check(
            all(type(v) is int for v in values) and len(values) == len(set(values)),
            "distinct typed resource identifiers: " + kind,
        )
        check(
            set(values).isdisjoint(CONTRACT[kind]),
            "SDK default memcpy reserved " + kind,
        )
    return copy.deepcopy(CONTRACT)
