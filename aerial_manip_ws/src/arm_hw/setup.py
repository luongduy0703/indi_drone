from glob import glob

from setuptools import setup

package_name = "arm_hw"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name, package_name + ".bench"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml", "README.md"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="luongduy",
    maintainer_email="tranluongduy99@gmail.com",
    description="assarm hardware (CoVip copy): firmware, calibration, UART bridge",
    license="TODO",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["uart_bridge = arm_hw.uart_bridge:main"]},
)
