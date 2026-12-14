"""Labeling tool: ground-truth labels for simulated detections, written as JSON and CSV."""
import os
import sys

_CORE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "ros2_ws", "src", "upl_perception")
if _CORE not in sys.path:
    sys.path.insert(0, _CORE)
