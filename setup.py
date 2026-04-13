from setuptools import setup, find_packages

with open("README.md", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="MaPR",
    version="1.0.0",
    author="Zishan Wang, Kuan-lin Huang",
    author_email="zishan.wang@mssm.edu",
    description="Predict master protein abundance regulators",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/WangZishan/MaPR",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21",
        "pandas>=1.3",
        "scipy>=1.7",
        "statsmodels>=0.13",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
    ],
)
