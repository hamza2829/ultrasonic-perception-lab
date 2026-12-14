"""height_estimator: LiDAR cluster top fused with ultrasonic beam bounds; publishes JSON objects."""
import json

from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, String

from upl_perception.detection import Detection
from upl_perception.height import estimate_height
from upl_perception.layout import FRONT_BUMPER

from ._common import spin


class HeightEstimator(Node):
    def __init__(self):
        super().__init__("height_estimator")
        self.distances = [float("nan")] * len(FRONT_BUMPER)
        self.pub = self.create_publisher(String, "objects_3d", 10)
        self.create_subscription(String, "detections", self.on_detections, 10)
        self.create_subscription(Float32MultiArray, "ultrasonic/distances", self.on_distances, 10)

    def on_distances(self, msg):
        self.distances = list(msg.data)

    def on_detections(self, msg):
        out = []
        for d in json.loads(msg.data):
            det = Detection.from_dict(d)
            rec = det.to_dict()
            rec["height"] = estimate_height(det, FRONT_BUMPER, self.distances).to_dict()
            out.append(rec)
        self.pub.publish(String(data=json.dumps(out)))


def main(args=None):
    spin(HeightEstimator, args)
