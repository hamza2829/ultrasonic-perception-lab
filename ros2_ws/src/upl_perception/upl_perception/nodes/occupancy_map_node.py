"""occupancy_map: single-frame log-odds grid from LiDAR rays and ultrasonic arcs."""
import numpy as np
from nav_msgs.msg import OccupancyGrid as GridMsg
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray

from upl_perception.layout import FRONT_BUMPER, LIDAR
from upl_perception.occupancy import OccupancyGrid

from ._common import spin


class OccupancyMap(Node):
    def __init__(self):
        super().__init__("occupancy_map")
        self.declare_parameter("resolution", 0.1)
        self.distances = [float("nan")] * len(FRONT_BUMPER)
        self.pub = self.create_publisher(GridMsg, "occupancy", 10)
        self.create_subscription(Float32MultiArray, "lidar/points", self.on_points, 10)
        self.create_subscription(Float32MultiArray, "ultrasonic/distances", self.on_distances, 10)

    def on_distances(self, msg):
        self.distances = list(msg.data)

    def on_points(self, msg):
        g = OccupancyGrid(resolution=float(self.get_parameter("resolution").value))
        g.update_lidar(np.asarray(msg.data, dtype=float).reshape(-1, 3), (LIDAR.x, LIDAR.y))
        for s, d in zip(FRONT_BUMPER, self.distances):
            g.update_ultrasonic(s, d)
        out = GridMsg()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = "base_link"
        out.info.resolution = float(g.res)
        out.info.width = g.nx
        out.info.height = g.ny
        out.info.origin.position.x = g.x_min
        out.info.origin.position.y = g.y_min
        out.info.origin.orientation.w = 1.0
        out.data = g.to_ros_data()
        self.pub.publish(out)


def main(args=None):
    spin(OccupancyMap, args)
