# ultrasonic-perception-lab: documentation

A small, honest simulation of an ultrasonic + LiDAR perception pipeline for a car, written as
plain Python modules with thin ROS 2 node wrappers. **All data is simulated.** No real sensor,
no real vehicle and no recorded data were used anywhere.

## Architecture

```
            sim/ (the "world")                          ros2_ws/src/upl_perception (the "car")
 ┌──────────────────────────────────┐
 │ scene.py   random boxes with     │   echoes (t, amplitude)   ┌──────────────────────┐
 │            known class + height  │ ───────────────────────▶  │ distance_estimator   │ tof.py
 │ ultrasonic.py  6 bumper sensors, │   + measured temperature  │ ToF -> distance      │
 │   speed of sound(T), jitter,     │                           └─────────┬────────────┘
 │   dropouts, multipath, clutter   │                                     │ distances
 │ lidar.py   16-channel ray cast   │   point cloud (x,y,z)     ┌─────────▼────────────┐
 │            noise + dropouts      │ ─────────────┬──────────▶ │ object_detector      │ detection.py
 └──────────────────────────────────┘              │            │ cluster + US-only    │
                                                   │            └─────────┬────────────┘
                                                   │                      │ detections
                                     ┌─────────────▼────────┐   ┌─────────▼────────────┐
                                     │ occupancy_map        │   │ height_estimator     │ height.py
                                     │ log-odds grid        │   │ LiDAR top + US beam  │
                                     │ occupancy.py         │   │ bounds               │
                                     └──────────────────────┘   └─────────┬────────────┘
                                                                          │
                     labeling/ (match to ground truth, JSON + CSV) ◀──────┘
                     ml/ (random forest vs threshold baseline, split by scene)
```

* `sim/` generates scenes and raw sensor data. It knows the ground truth.
* `ros2_ws/src/upl_perception/upl_perception/*.py` is the perception core. It has **no ROS
  imports** and is what the tests cover. The nodes in `upl_perception/nodes/` only translate
  messages and call the core. `sensor_sim` is the one node that imports `sim/`.
* `labeling/` runs the chain per scene, matches detections to ground truth and writes
  `detections.{json,csv}` and `objects.{json,csv}`.
* `ml/` trains a random forest on the labeled detections and compares it with a hand-written
  threshold rule.
* `run_pipeline.py` does all of the above and writes `results/metrics.json` and `results/results.md`.

ROS 2 topics (launch file `ros2_ws/src/upl_perception/launch/perception.launch.py`):

| node | subscribes | publishes |
|---|---|---|
| sensor_sim | | `ultrasonic/echoes` (String JSON), `lidar/points` (Float32MultiArray xyz), `scene/ground_truth` (String JSON) |
| distance_estimator | `ultrasonic/echoes` | `ultrasonic/distances` (Float32MultiArray, nan = no echo) |
| occupancy_map | `lidar/points`, `ultrasonic/distances` | `occupancy` (nav_msgs/OccupancyGrid) |
| object_detector | `lidar/points`, `ultrasonic/distances` | `detections` (String JSON) |
| height_estimator | `detections`, `ultrasonic/distances` | `objects_3d` (String JSON) |

The messages are deliberately simple (JSON strings and flat arrays) so the package needs only
`std_msgs` and `nav_msgs`.

## How ultrasonic time of flight works here

A transducer sends a short burst and listens. The echo from an object at distance `d` arrives
after the round trip time

    t = 2 d / c(T)        so        d = c(T) * t / 2

with the speed of sound in air depending on temperature (ideal gas approximation):

    c(T) = 331.3 * sqrt(1 + T / 273.15)  m/s       (331.3 m/s at 0 °C, 343.2 m/s at 20 °C)

If the car assumes 20 °C on a −10 °C day, every distance is about 5 % too long. The estimator
therefore uses the (noisy, σ = 1 °C) ambient temperature reading; the results also show the
uncompensated variant.

What the simulator adds on top of the ideal echo:

| effect | model |
|---|---|
| timing jitter | Gaussian, σ = 30 µs (≈ 5 mm) |
| amplitude | class reflectivity / d², log-normal noise |
| dropout | each direct echo lost with p = 0.08 |
| multipath | ghost echo with p = 0.15, path 1.4–2.2× longer, 30–70 % amplitude |
| clutter | Poisson(1) random weak echoes per ping |
| blind zone | nothing closer than 0.2 m |
| vertical beam | ±12°, sensor at 0.5 m: an object is only heard if its top is above `0.5 − r·tan 12°` (low curbs close to the bumper are invisible) |

The estimator takes the first echo above an amplitude threshold in each of 3 pings and reports
the median if at least 2 pings agree to have an echo. A single spurious or ghost echo is then
rejected.

The vertical beam geometry is also used for height: if a sensor hears an object at range `r`,
the object is at least `0.5 − r·tan 12°` high; if a close object sits in a sensor's cone and the
sensor stays silent, the object is lower than that. LiDAR (roof, 1.8 m, −15°…+5°) gives the top
of the points it hits, which underestimates height (channel spacing) and cannot see tall poles
above its top channel or low objects close to the car.

## Results

Pending the first CI run.

## Limits

* All data is simulated by this repository. Nothing was validated on a real sensor or vehicle,
  so none of the numbers say anything about real-world performance.
* Objects are axis-aligned boxes on flat ground. No rotation, no slopes, no moving objects,
  no ego motion, no time tracking: every scene is a single frame.
* The acoustic model is geometric (ray sampling in a cone), not a wave simulation. Reflectivity
  values per class are made up. No cross-talk between sensors, no wind, no humidity.
* The LiDAR has no beam divergence, no intensity and no rain/fog effects.
* The classifier learns the simulator. Its accuracy mostly reflects how separable the simulated
  classes are; a different simulator would give different numbers.
* The ROS 2 job only checks that the nodes build, start and publish. It does not measure accuracy
  inside ROS; accuracy is measured by `run_pipeline.py` on the same core modules.

## Running

Everything runs in GitHub Actions (`.github/workflows/ci.yml`):

* `tests-and-pipeline`: `pytest`, then `python run_pipeline.py --scenes 400 --seed 0`, then the
  standalone labeling tool. `results/` is uploaded as an artifact and the results table is added
  to the job summary.
* `ros2-smoke`: in the `ros:jazzy-ros-base` container, `colcon build`, `ros2 launch` all five nodes
  and wait for one message on `/ultrasonic/distances`, `/objects_3d` and `/occupancy`.

## Change log of settings

Settings live in `configs/default.json`.

* 0.1.0: initial settings (see configs/default.json).
