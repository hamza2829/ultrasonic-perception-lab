"""sensor_sim: publishes simulated ultrasonic echoes, LiDAR points and scene ground truth."""
import json

import numpy as np
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, String

from sim.lidar import LidarConfig, simulate_lidar
from sim.scene import generate_scene
from sim.ultrasonic import UltrasonicConfig, measure_temperature, simulate_ultrasonic

from ._common import spin


class SensorSim(Node):
    def __init__(self):
        super().__init__("sensor_sim")
        self.declare_parameter("seed", 0)
        self.declare_parameter("rate_hz", 2.0)
        self.declare_parameter("frames_per_scene", 10)
        self.declare_parameter("temp_sensor_sigma_c", 1.0)
        self.rng = np.random.default_rng(int(self.get_parameter("seed").value))
        self.frames_per_scene = int(self.get_parameter("frames_per_scene").value)
        self.sigma = float(self.get_parameter("temp_sensor_sigma_c").value)
        self.us_cfg, self.lidar_cfg = UltrasonicConfig(), LidarConfig()
        self.frame, self.scene = 0, None
        self.pub_echo = self.create_publisher(String, "ultrasonic/echoes", 10)
        self.pub_lidar = self.create_publisher(Float32MultiArray, "lidar/points", 10)
        self.pub_gt = self.create_publisher(String, "scene/ground_truth", 10)
        self.create_timer(1.0 / float(self.get_parameter("rate_hz").value), self.tick)

    def tick(self):
        if self.scene is None or self.frame % self.frames_per_scene == 0:
            self.scene = generate_scene(self.frame // self.frames_per_scene, self.rng)
        self.frame += 1
        self.pub_gt.publish(String(data=json.dumps(self.scene.to_dict())))
        readings = simulate_ultrasonic(self.scene, self.rng, self.us_cfg)
        payload = {"frame": self.frame, "temperature_c": measure_temperature(self.scene, self.rng, self.sigma),
                   "readings": [{"sensor_id": r["sensor_id"], "pings": r["pings"]} for r in readings]}
        self.pub_echo.publish(String(data=json.dumps(payload)))
        pts, _ = simulate_lidar(self.scene, self.rng, self.lidar_cfg)
        msg = Float32MultiArray()
        msg.data = pts.astype(np.float32).ravel().tolist()
        self.pub_lidar.publish(msg)


def main(args=None):
    spin(SensorSim, args)
