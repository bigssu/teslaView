"""Self-test of the protocol: returns its input."""


def run(args, *arrays):
    if args.get("fail"):
        raise ValueError("requested failure")
    return args, list(arrays)
