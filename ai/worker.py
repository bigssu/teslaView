"""Neural network inference for dashsplat-rs. Started and fed by crates/ai.

Protocol, both ways: one JSON line, then the raw bytes of the arrays it lists as [dtype, shape].
An op is a function (args: dict, *arrays) -> (JSON-serialisable result, list of arrays), found as
`ops_<name>.py:run` beside this file, so each model's imports load only when it is used.
"""

import gc
import importlib
import json
import sys
import traceback

import numpy as np

# Libraries print to stdout; keep the protocol stream to ourselves.
source, sink = sys.stdin.buffer, sys.stdout.buffer
sys.stdout = sys.stderr


def read_exact(n):
    buf = bytearray(n)
    view, at = memoryview(buf), 0
    while at < n:
        k = source.readinto(view[at:])
        if not k:
            raise EOFError
        at += k
    return buf


def main():
    loaded = run = None
    while line := source.readline():
        req = json.loads(line)
        arrays = []
        for dtype, shape in req["arrays"]:
            d = np.dtype("<" + dtype if dtype[1:] != "1" else dtype)
            arrays.append(np.frombuffer(read_exact(int(np.prod(shape)) * d.itemsize), d).reshape(shape))
        try:
            if req["op"] != loaded:
                # One op at a time: 12 GB of video memory does not hold two. Its network goes with its module.
                sys.modules.pop(f"ops_{loaded}", None)
                loaded = run = None
                gc.collect()
                if "torch" in sys.modules:
                    sys.modules["torch"].cuda.empty_cache()
                run = importlib.import_module("ops_" + req["op"]).run
                loaded = req["op"]
            result, out = run(req["args"], *arrays)
            out = [np.ascontiguousarray(a) for a in out]
        except Exception:
            sink.write((json.dumps({"error": traceback.format_exc()}) + "\n").encode())
            sink.flush()
            continue
        heads = [[a.dtype.str[1:], a.shape] for a in out]
        sink.write((json.dumps({"result": result, "arrays": heads}) + "\n").encode())
        for a in out:
            sink.write(a.tobytes())
        sink.flush()


if __name__ == "__main__":
    main()
