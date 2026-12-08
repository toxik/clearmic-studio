"""Keeps the graphics processor in its fast state while the live mic runs.

macOS lowers the speed of the graphics processor when the load comes in short
bursts with pauses, which is how a real-time audio engine works. The engine
then needs about twice the time for each block. A few seconds of continuous
small work bring the fast state back for about 20 seconds. This helper does
such a burst at a fixed interval. It stops when its parent process stops.
"""

import os
import sys
import time

import mlx.core as mx

BURST_S = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
PAUSE_S = float(sys.argv[2]) if len(sys.argv) > 2 else 14.0


def main() -> None:
    parent = os.getppid()
    a = mx.random.normal((4, 4))
    while os.getppid() == parent:
        end = time.monotonic() + BURST_S
        while time.monotonic() < end:
            mx.eval(a @ a)
        end = time.monotonic() + PAUSE_S
        while time.monotonic() < end and os.getppid() == parent:
            time.sleep(0.25)


if __name__ == "__main__":
    main()
