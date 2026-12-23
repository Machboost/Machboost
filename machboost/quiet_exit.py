"""End a helper process quietly when native code fails in it.

macOS shows "quit unexpectedly" for every process that dies of a signal such as a
segmentation fault. A damaged document may well cause one inside a PDF library, and is no
reason to alarm anybody. With ``_exit`` as the handler, the process just ends with an
error code, which its parent reports as a file that could not be read.
"""

from __future__ import annotations

import ctypes
import signal
import sys


FATAL_SIGNALS = (
    signal.SIGSEGV, signal.SIGBUS, signal.SIGABRT, signal.SIGILL, signal.SIGFPE, signal.SIGTRAP, signal.SIGSYS,
)
SIGNAL_STACK_BYTES = 128 * 1024
SA_ONSTACK = 0x0001

_kept: list[object] = []


class _Action(ctypes.Structure):
    """struct sigaction from <sys/signal.h>"""

    _fields_ = [("handler", ctypes.c_void_p), ("mask", ctypes.c_uint32), ("flags", ctypes.c_int)]


class _Stack(ctypes.Structure):
    """stack_t from <sys/signal.h>"""

    _fields_ = [("base", ctypes.c_void_p), ("size", ctypes.c_size_t), ("flags", ctypes.c_int)]


def exit_quietly_on_crash() -> bool:
    """Install the handlers, and report whether all of them are in place."""
    if sys.platform != "darwin":
        return False
    system = ctypes.CDLL(None, use_errno=True)
    leave = ctypes.cast(system._exit, ctypes.c_void_p).value
    # A stack that ran over has no room left for a handler, so it gets one of its own.
    memory = ctypes.create_string_buffer(SIGNAL_STACK_BYTES)
    _kept.append(memory)
    stack = _Stack(ctypes.cast(memory, ctypes.c_void_p), SIGNAL_STACK_BYTES, 0)
    ready = system.sigaltstack(ctypes.byref(stack), None) == 0
    for number in FATAL_SIGNALS:
        system.sigaction(int(number), ctypes.byref(_Action(leave, 0, SA_ONSTACK)), None)
        installed = _Action()
        system.sigaction(int(number), None, ctypes.byref(installed))
        ready = ready and installed.handler == leave and bool(installed.flags & SA_ONSTACK)
    return ready
