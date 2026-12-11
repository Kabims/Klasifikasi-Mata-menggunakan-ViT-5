from setuptools import setup, find_packages

setup(
    name="eyevit5",
    version="0.1.0",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=[
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        "timm>=0.4.12",
        "numpy>=1.26.0",
        "einops>=0.7.0",
        "scikit-learn>=1.3.0",
        "scipy>=1.11.0",
        "iterative-stratification>=0.1.7",
        "pandas>=2.0.0",
        "openpyxl>=3.1.0",
        "pyyaml>=6.0",
        "opencv-python-headless>=4.8.0",
        "matplotlib>=3.7.0",
        "huggingface_hub>=0.20.0",
        "tqdm>=4.65.0",
    ],
)
