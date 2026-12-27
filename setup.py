# setup.py (not pyproject-only) so that old pip on the Jetson Nano (Python 3.6) can install it.
from setuptools import find_packages, setup

setup(
    name="verifystack",
    version="0.1.0",
    description="Make ML models run fast and predictably on edge chips: profile, verify, tune.",
    packages=find_packages(exclude=["tests"]),
    package_data={"verifystack": ["_lib/*.so"]},
    python_requires=">=3.6",
    install_requires=["numpy"],
    extras_require={
        # laptop / desktop: ONNX Runtime + onnx (model building, INT8 quantization)
        "cpu": ["onnxruntime", "onnx"],
        "images": ["pillow"],
        "dev": ["pytest"],
    },
    entry_points={"console_scripts": ["verifystack=verifystack.cli:main"]},
)
