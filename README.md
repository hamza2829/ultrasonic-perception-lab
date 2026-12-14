# ultrasonic-perception-lab

[![CI](https://github.com/hamza2829/ultrasonic-perception-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/hamza2829/ultrasonic-perception-lab/actions/workflows/ci.yml)

Simulated ultrasonic + LiDAR perception for a car: synthetic scenes, time of flight distance
estimation, occupancy grid, object detection, height estimation, labeling and a small classifier,
with ROS 2 (Jazzy) style nodes. **Everything is simulated; no real sensors or vehicle.**

| folder | content |
|---|---|
| `sim/` | scene generator, ultrasonic echo simulator, LiDAR ray caster |
| `ros2_ws/src/upl_perception/` | ROS 2 Python package: plain-Python core + 5 nodes + launch file |
| `labeling/` | matches detections to ground truth, writes JSON and CSV |
| `ml/` | random forest vs threshold baseline, split by scene |
| `configs/` | all settings |
| `tests/` | pytest suite |
| `docs/` | architecture, time of flight, results, limits, change log |

Full documentation and results: [docs/README.md](docs/README.md).

All runs happen in GitHub Actions; see the latest CI run for `results/` artifacts.

License: MIT.
