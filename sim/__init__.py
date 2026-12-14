"""Synthetic scene and sensor simulator. Everything here is simulated; no real sensor data."""
import os
import sys

_CORE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "ros2_ws", "src", "upl_perception")
if _CORE not in sys.path:
    sys.path.insert(0, _CORE)
