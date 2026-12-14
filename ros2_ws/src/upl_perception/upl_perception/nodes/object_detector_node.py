"""object_detector: clusters LiDAR points, adds ultrasonic-only detections; publishes JSON."""
import json

import numpy as np
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, String

from upl_perception.detection import detect_objects
from upl_perception.layout import FRONT_BUMPER

from ._common import spin


class ObjectDetector(Node):
    def __init__(self):
        super().__init__("object_detector")
        self.declare_parameter("z_ground", 0.08)
        self.declare_parameter("radius", 0.45)
        self.declare_parameter("min_points", 3)
        self.distances = [float("nan")] * len(FRONT_BUMPER)
        self.pub = self.create_publisher(String, "detections", 10)
        self.create_subscription(Float32MultiArray, "lidar/points", self.on_points, 10)
        self.create_subscription(Float32MultiArray, "ultrasonic/distances", self.on_distances, 10)

    def on_distances(self, msg):
        self.distances = list(msg.data)

    def on_points(self, msg):
        p = self.get_parameter
        dets = detect_objects(np.asarray(msg.data, dtype=float).reshape(-1, 3), FRONT_BUMPER, self.distances,
                              z_ground=float(p("z_ground").value), radius=float(p("radius").value),
                              min_points=int(p("min_points").value))
        self.pub.publish(String(data=json.dumps([d.to_dict() for d in dets])))


def main(args=None):
    spin(ObjectDetector, args)
