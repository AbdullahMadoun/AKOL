"""Judge-owned child-side runtime for Python tracks. Not editable by the agent.

Same protocol as akol_driver.cpp (load <manifest>, warmup, empty, go, fetch, quit). The
candidate module is `kernel.py` next to this file and must define

    run(inputs: dict[str, ndarray], outputs: dict[str, ndarray], params: dict) -> None

Inputs are read-only arrays; results are written into the output arrays.
`--load-only` imports the module and checks `run` exists (used by `check`).
"""

import _posixshmem
import mmap
import os
import sys

DTYPES = {"f8": "float64", "i8": "int64", "i4": "int32"}


# Why: buffers are POSIX shared memory the judge created (the same transport
# in every language); inputs are mapped read-only.
def read_manifest(path):
    """Map every buffer named in the manifest; return (inputs, outputs, params, maps)."""
    import numpy as np

    inputs, outputs, params, maps = {}, {}, {}, []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if not parts:
                continue
            kind, name = parts[0], parts[1]
            if kind in ("in", "out"):
                ndim = int(parts[3])
                shape = tuple(int(x) for x in parts[4 : 4 + ndim])
                dtype = np.dtype(DTYPES[parts[2]])
                count = int(np.prod(shape))
                writable = kind == "out"
                fd = _posixshmem.shm_open(parts[4 + ndim], os.O_RDWR if writable else os.O_RDONLY, mode=0)
                mapped = mmap.mmap(fd, max(count * dtype.itemsize, 1), prot=mmap.PROT_READ | (mmap.PROT_WRITE if writable else 0))
                os.close(fd)
                maps.append(mapped)
                # frombuffer gives a plain ndarray (Numba rejects np.memmap).
                array = np.frombuffer(mapped, dtype=dtype, count=count).reshape(shape)
                (outputs if writable else inputs)[name] = array
            elif kind == "fparam":
                params[name] = float(parts[2])
            elif kind == "iparam":
                params[name] = int(parts[2])
    return inputs, outputs, params, maps


def main():
    # Keep the protocol on a private descriptor; the kernel's prints go to stderr.
    reply = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import kernel

    if not callable(getattr(kernel, "run", None)):
        print("kernel.py must define run(inputs, outputs, params)", file=sys.stderr)
        return 4
    if sys.argv[1:] == ["--load-only"]:
        return 0

    def say(word):
        reply.write(word + "\n")
        reply.flush()

    inputs = outputs = params = maps = None
    for command in sys.stdin:
        command = command.strip()
        if command.startswith("load "):
            inputs, outputs, params, maps = read_manifest(command[5:])
            say("loaded")
        elif command == "warmup":
            kernel.run(inputs, outputs, params)
            say("ready")
        elif command == "empty":
            say("done")
        elif command == "go":
            kernel.run(inputs, outputs, params)
            say("done")
        elif command == "fetch":
            # Shared memory is already visible to the judge: nothing to flush or
            # copy on a CPU (the same in every language).
            say("fetched")
        elif command == "quit":
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
