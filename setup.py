from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="statarb-pairs-trading",
    version="1.0.0",
    author="Your Name",
    description="Market-neutral pairs trading engine using cointegration-based signals",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/YOUR_USERNAME/statarb-pairs-trading",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "yfinance>=0.2.38",
        "pandas>=2.1.0",
        "numpy>=1.26.0",
        "statsmodels>=0.14.0",
        "scipy>=1.11.0",
        "matplotlib>=3.8.0",
        "vectorbt>=0.26.0",
        "reportlab>=4.0.0",
        "tqdm>=4.66.0",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Office/Business :: Financial :: Investment",
    ],
)
