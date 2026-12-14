"""distance_estimator: ultrasonic time of flight echoes -> one distance per sensor (nan = none)."""
import json

from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, String

from upl_perception.layout import FRONT_BUMPER
from upl_perception.tof import estimate_distance

from ._common import spin


class DistanceEstimator(Node):
    def __init__(self):
        super().__init__("distance_estimator")
        self.declare_parameter("threshold", 0.03)
        self.declare_parameter("min_valid", 2)
        self.declare_parameter("temperature_compensation", True)
        self.declare_parameter("assumed_temp_c", 20.0)
        self.pub = self.create_publisher(Float32MultiArray, "ultrasonic/distances", 10)
        self.create_subscription(String, "ultrasonic/echoes", self.on_echoes, 10)

    def param(self, name):
        return self.get_parameter(name).value

    def on_echoes(self, msg):
        p = json.loads(msg.data)
        temp = p["temperature_c"] if self.param("temperature_compensation") else float(self.param("assumed_temp_c"))
        pings = {r["sensor_id"]: r["pings"] for r in p["readings"]}
        out = Float32MultiArray()
        out.data = [float(estimate_distance(pings.get(s.sensor_id, []), temp, float(self.param("threshold")),
                                            min_valid=int(self.param("min_valid")))) for s in FRONT_BUMPER]
        self.pub.publish(out)


def main(args=None):
    spin(DistanceEstimator, args)
