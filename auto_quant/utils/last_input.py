"""Remember what was computed from the last tensor seen, for as long as that tensor lives."""

from __future__ import annotations

import weakref


def _version(tensor):
    return None if tensor.is_inference() else tensor._version


class LastInput:
    """One slot: the last source tensor and the value computed from it.

    Several modules that read one activation (q / k / v projections, the input
    projections of a linear attention, both input projections of an expert) get
    the same tensor object. The first of them computes the transformed input and
    the others find it here. The slot only holds a weak reference to the source,
    and the value goes with it; a source changed in place is a different one.
    Copies and pickles of a slot are empty.
    """

    __slots__ = ("_source", "_state", "_value", "__weakref__")

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self._source = self._state = self._value = None

    def get(self, source, key=None):
        """The value kept for ``source`` under ``key``, or ``None``."""
        if self._source is None or self._source() is not source or self._state != (key, _version(source)):
            return None
        return self._value

    def put(self, source, value, key=None):
        """Keep ``value`` for ``source``; returns ``value``."""
        slot = weakref.ref(self)

        def gone(reference):
            memo = slot()
            if memo is not None and memo._source is reference:
                memo.clear()

        self._source, self._state, self._value = weakref.ref(source, gone), (key, _version(source)), value
        return value

    def __deepcopy__(self, memo):
        return type(self)()

    def __reduce__(self):
        return type(self), ()
