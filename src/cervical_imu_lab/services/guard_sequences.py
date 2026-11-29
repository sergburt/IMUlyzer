"""Bounded native scalar-tree batches for ephemeral Publication content guards.

This does not encode scientific identities. Exact built-in types only: custom
containers, NumPy scalars and dataclasses must retain the typed guard traversal.
"""

import json

_SCALARS = (str, int, float, bool, type(None))


def scalar_tree_bytes(value, checkpoint, *, max_nodes=65536, max_bytes=2 * 1024 * 1024):
    """Return equivalent list/tuple JSON or None for typed/oversized subtrees.

    Validate iteratively without copying the nested tree. Bound both work per
    C encoding call and its temporary allocation; callers subdivide on None.
    Cycles hit the depth/work bound and fall back to the explicit cycle guard.
    """
    stack = [iter((value,))]
    nodes, estimate = 0, 0
    while stack:
        try:
            child = next(stack[-1])
        except StopIteration:
            stack.pop()
            continue
        nodes += 1
        if nodes % 1024 == 0:
            checkpoint()
        if nodes > max_nodes:
            return None
        kind = type(child)
        if kind is str:
            # Astral characters require TWO six-byte surrogate escapes.
            estimate += 12 * len(child) + 3  # escapes, quotes and comma
        elif kind is int:
            estimate += max(4, child.bit_length() // 3 + 4)
        elif kind in _SCALARS:
            estimate += 32
        elif kind in (list, tuple):
            estimate += 3
            if len(stack) >= 100:
                return None
            stack.append(iter(child))
        else:
            return None
        if estimate > max_bytes:
            return None
    checkpoint()
    encoded = json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    checkpoint()
    return encoded
