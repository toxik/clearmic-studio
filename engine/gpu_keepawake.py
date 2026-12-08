"""Keeps the graphics processor in its fast state while the live mic runs.

macOS lowers the speed of the graphics processor when the load comes in short
bursts with pauses, which is how a real-time audio engine works. A continuous
small load next to the engine keeps the fast state.

The first version did a burst of 3 s and then a pause of 14 s. The live log
showed about 13 ms for each block in the burst and about 18 ms in the pause.
The default is now a continuous load, which uses about 40 percent of one
processor core. A pause above zero brings the old cycle back.

This helper stops when its parent process stops.
"""

import os
import sys
import time

import mlx.core as mx

BURST_S = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
PAUSE_S = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0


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
