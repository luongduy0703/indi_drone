from glob import glob

from setuptools import setup

package_name = "aerial_manip_sim"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name, package_name + ".assarm_task", package_name + ".webcam_perception"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="luongduy",
    maintainer_email="tranluongduy99@gmail.com",
    description="f450_arm aerial manipulation in SITL (Phase 6 B)",
    license="BSD-3-Clause",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "offboard_bridge = aerial_manip_sim.offboard_bridge:main",
            "arm_motion = aerial_manip_sim.arm_motion:main",
            "stand_publisher = aerial_manip_sim.stand_publisher:main",
            "mission = aerial_manip_sim.mission:main",
            "wait_topic = aerial_manip_sim.wait_topic:main",
            "arm_servo = aerial_manip_sim.arm_servo:main",
            "indi_arm_model = aerial_manip_sim.indi_arm_model:main",
            "onboard_vision = aerial_manip_sim.onboard_vision:main",
            "joint_step_test = aerial_manip_sim.joint_step_test:main",
            "servo_model = aerial_manip_sim.servo_model:main",
            "fake_mocap = aerial_manip_sim.fake_mocap:main",
            "drone_task_manager = aerial_manip_sim.assarm_task.task_manager:main",
            "webcam_table_localizer = aerial_manip_sim.webcam_perception.table_localizer:main",
            "webcam_object_localizer = aerial_manip_sim.webcam_perception.object_localizer:main",
        ],
    },
)
