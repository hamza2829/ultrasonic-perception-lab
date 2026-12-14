from setuptools import setup

package_name = "upl_perception"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name, package_name + ".nodes"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/perception.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Hamza Sohail",
    maintainer_email="hamzashiekh2829@gmail.com",
    description="Simulated ultrasonic + LiDAR perception nodes",
    license="MIT",
    entry_points={
        "console_scripts": [
            "sensor_sim = upl_perception.nodes.sensor_sim_node:main",
            "distance_estimator = upl_perception.nodes.distance_estimator_node:main",
            "occupancy_map = upl_perception.nodes.occupancy_map_node:main",
            "object_detector = upl_perception.nodes.object_detector_node:main",
            "height_estimator = upl_perception.nodes.height_estimator_node:main",
        ],
    },
)
