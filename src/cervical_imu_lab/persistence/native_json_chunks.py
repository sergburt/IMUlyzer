"""Bounded stdlib C encoding with the existing canonical JSON byte contract.

Large containers are framed recursively; small plain subtrees use the same
stdlib encoder in native mode. No alternate float or escaping implementation.
Unsupported/custom objects retain the original incremental encoder behavior.
"""

from itertools import islice


def _bounded_plain(value, *, nodes=4096, byte_budget=256 * 1024):
    stack = [iter((value,))]
    while stack:
        try:
            item = next(stack[-1])
        except StopIteration:
            stack.pop()
            continue
        nodes -= 1
        if nodes < 0 or byte_budget < 0 or len(stack) > 100:
            return False
        kind = type(item)
        if kind is str:
            byte_budget -= 12 * len(item) + 3
        elif kind is int:
            byte_budget -= item.bit_length() // 3 + 4
        elif kind in (float, bool, type(None)):
            byte_budget -= 32
        elif kind in (list, tuple):
            byte_budget -= 3
            stack.append(iter(item))
        elif kind is dict:
            byte_budget -= 3
            if len(item) > nodes or any(type(key) is not str for key in item):
                return False
            stack.append(iter(item.values()))
            stack.append(iter(item))
        else:
            return False
    return byte_budget >= 0


def native_json_chunks(value, encoder, checkpoint):
    """Yield canonical UTF-8 bytes, checking cancellation between bounded units."""
    active = set()

    def legacy(item):
        chunks = encoder.iterencode(item)
        while batch := tuple(islice(chunks, 2048)):
            checkpoint()
            yield "".join(batch).encode("utf-8")

    def visit(item):
        checkpoint()
        if _bounded_plain(item):
            # JSONEncoder.encode uses the native encoder, with precisely the
            # same sorted-key/float/escaping policies as iterencode.
            yield encoder.encode(item).encode("utf-8")
            return
        kind = type(item)
        if kind not in (list, tuple, dict) or (
            kind is dict and any(type(key) is not str for key in item)
        ):
            yield from legacy(item)
            return
        identity = id(item)
        if identity in active:
            raise ValueError("Circular reference detected")
        active.add(identity)
        try:
            if kind is dict:
                yield b"{"
                for index, key in enumerate(sorted(item)):
                    if index:
                        yield b","
                    yield encoder.encode(key).encode("utf-8")
                    yield b":"
                    yield from visit(item[key])
                yield b"}"
            else:
                yield b"["
                for start in range(0, len(item), 256):
                    checkpoint()
                    if start:
                        yield b","
                    batch = item[start:start + 256]
                    if _bounded_plain(batch):
                        yield encoder.encode(batch)[1:-1].encode("utf-8")
                    else:
                        for index, child in enumerate(batch):
                            if index:
                                yield b","
                            yield from visit(child)
                yield b"]"
        finally:
            active.remove(identity)

    yield from visit(value)
    checkpoint()
