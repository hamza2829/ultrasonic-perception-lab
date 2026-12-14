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

From CI run [49266420946](https://github.com/hamza2829/ultrasonic-perception-lab/actions/runs/49266420946) (`python run_pipeline.py --scenes 400 --seed 0`, config 0.1.0). Simulated data only.

### Ultrasonic distance (time of flight)

| estimator | detection rate | MAE [m] | median [m] | p95 [m] | gross err >0.3 m | false alarms |
|---|---|---|---|---|---|---|
| median3_compensated | 0.894 | 0.036 | 0.004 | 0.017 | 0.028 | 0.004 |
| single_ping_compensated | 0.846 | 0.104 | 0.005 | 0.725 | 0.058 | 0.030 |
| median3_uncompensated_20C | 0.885 | 0.091 | 0.049 | 0.199 | 0.028 | 0.005 |

Median absolute error by true air temperature:

| estimator | -10..5 C | 5..25 C | 25..35 C |
|---|---|---|---|
| median3_compensated | 0.0046 | 0.0039 | 0.0041 |
| median3_uncompensated_20C | 0.1194 | 0.0276 | 0.0447 |

### Detection

objects 1429, detections 1743, recall 0.920, clutter fraction 0.033, duplicate detections 371

| | curb | pole | pedestrian | car | 0-5 m | 5-9 m | 9-100 m |
|---|---|---|---|---|---|---|---|
| recall | 0.755 | 0.958 | 0.975 | 1.000 | 0.841 | 0.981 | 0.886 |

### Height (matched detections)

| kind | n lidar | MAE lidar only [m] | MAE fused [m] | bias fused [m] | n ultrasonic only | MAE ultrasonic only [m] |
|---|---|---|---|---|---|---|
| curb | 200 | 0.015 | 0.015 | -0.006 | 261 | 0.125 |
| pole | 406 | 0.150 | 0.150 | -0.150 | 6 | 1.672 |
| pedestrian | 381 | 0.078 | 0.078 | -0.078 | 4 | 1.602 |
| car | 426 | 0.039 | 0.039 | -0.035 | 1 | 1.613 |

### Occupancy grid

mean precision 0.977, mean object hit rate 0.897, mean occupied cells 82.6

### Classification (test split by scene)

train 1190 detections / 280 scenes, test 553 / 120

| model | accuracy | macro F1 | recall car | recall clutter | recall curb | recall pedestrian | recall pole |
|---|---|---|---|---|---|---|---|
| random forest | 0.937 | 0.852 | 0.962 | 0.333 | 0.970 | 0.971 | 0.956 |
| threshold baseline | 0.864 | 0.711 | 0.712 | 0.000 | 1.000 | 0.971 | 0.978 |

| slice | n | random forest acc | baseline acc |
|---|---|---|---|
| 0-5 m | 117 | 0.829 | 0.803 |
| 5-9 m | 263 | 0.962 | 0.897 |
| 9-100 m | 173 | 0.971 | 0.855 |
| lidar | 446 | 0.980 | 0.899 |
| ultrasonic | 107 | 0.757 | 0.720 |

Where the model loses to the baseline:

- class car precision: baseline 1.000 > model 0.987
- class curb recall: baseline 1.000 > model 0.970
- class pedestrian precision: baseline 0.962 > model 0.944
- class pole recall: baseline 0.978 > model 0.956

### What these numbers say (and do not say)

* Temperature compensation matters: without it the median error rises from 4 mm to 12 cm on cold
  days (−10…5 °C). Taking the median of 3 pings cuts gross errors (ghosts, clutter) from 5.8 % to
  2.8 % and false alarms from 3.0 % to 0.4 %, at no cost in median error.
* Curbs are the hard case: recall 0.755. Close to the bumper they are below the ultrasonic beam and
  below the LiDAR's lowest channel, so nothing sees them.
* Height fusion did **not** improve LiDAR-detected objects in this run (fused MAE equals LiDAR-only
  MAE for every class). The ultrasonic bound only helps when LiDAR misses the top, which almost
  never happened here. For objects seen only by ultrasonic the height is just a lower bound: fine
  for curbs (0.125 m MAE), useless for tall objects (>1.6 m MAE).
* LiDAR underestimates pole height (bias −0.15 m) because tall poles reach above its top channel.
* Duplicate detections are common (371): a car seen by LiDAR and also by an unexplained ultrasonic
  echo, or split into several clusters. They are labeled with the same class and counted.
* The random forest beats the threshold baseline overall (0.937 vs 0.864 accuracy, macro F1 0.852
  vs 0.711), mostly on cars (the baseline misses partly occluded cars that look narrow) and by
  recognising some clutter. It **loses** to the baseline on curb recall (0.970 vs 1.000), pole recall
  (0.956 vs 0.978) and car / pedestrian precision. Clutter recall is only 0.333 (few examples).
  Both are weakest at 0–5 m and on ultrasonic-only detections (0.757 vs 0.720).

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

| version | change | why |
|---|---|---|
| 0.1.0 | initial settings: 3 pings, median with >= 2 valid, amplitude threshold 0.03, assumed 20 °C for the uncompensated variant, thermometer sigma 1 °C, dropout 0.08, multipath 0.15, LiDAR 16 ch −15…+5°, 0.33° azimuth, sigma 2 cm, dropout 0.05, cluster radius 0.45 m, grid 0.1 m, random forest 200 trees, 30 % of scenes held out | first version |

No setting was tuned after looking at the results. The only change after the first CI run was a
test tolerance (LiDAR range noise) and how CI stops the ROS 2 launch.
