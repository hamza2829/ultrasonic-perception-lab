"""Launch the full simulated perception pipeline."""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg = "upl_perception"
    return LaunchDescription([
        Node(package=pkg, executable="sensor_sim", name="sensor_sim",
             parameters=[{"seed": 0, "rate_hz": 2.0, "frames_per_scene": 10}]),
        Node(package=pkg, executable="distance_estimator", name="distance_estimator",
             parameters=[{"threshold": 0.03, "min_valid": 2, "temperature_compensation": True}]),
        Node(package=pkg, executable="occupancy_map", name="occupancy_map", parameters=[{"resolution": 0.1}]),
        Node(package=pkg, executable="object_detector", name="object_detector",
             parameters=[{"z_ground": 0.08, "radius": 0.45, "min_points": 3}]),
        Node(package=pkg, executable="height_estimator", name="height_estimator"),
    ])
