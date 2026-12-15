from glob import glob

from setuptools import setup

package_name = "elf101_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Adoo Darko Jonathan",
    description="Elf-101 packing node",
    license="MIT",
    entry_points={
        "console_scripts": [
            "elf_node = elf101_ros.elf_node:main",
        ],
    },
)
