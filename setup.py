
from setuptools import setup
from setuptools import find_packages

setup(
    name="ugvs",
    version="1.0.0",
    description="Uncertainty-Guided Visual Search — multi-step grounded visual reasoning",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.4.0",
        "transformers>=4.57.0,<5.0",
        "pillow>=10.0.0",
        "numpy>=1.24.0",
        "tqdm>=4.66.0",
        "datasets>=2.18.0",
        "accelerate>=1.1.0",
        "peft>=0.13.0",
        "openai>=1.68.0",
    ],
)
