from glob import glob

from setuptools import setup

package_name = "arm_perception"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml", "README.md"]),
        ("share/" + package_name + "/calib", glob("calib/*")),
        ("share/" + package_name + "/config", glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="luongduy",
    maintainer_email="tranluongduy99@gmail.com",
    description="assarm perception (CoVip copy): detector, objects3d, camera calibration",
    license="TODO",
    tests_require=["pytest"],
    entry_points={"console_scripts": []},
)
