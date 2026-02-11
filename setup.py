from setuptools import setup, find_packages

setup(
    name="truthstack-langchain",
    version="0.1.0",
    description="LangChain toolkit for TruthStack supplement-drug interaction API",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="TruthStack",
    url="https://github.com/TruthStack1/truthstack-langchain",
    py_modules=["truthstack_toolkit"],
    install_requires=[
        "langchain-core>=0.1.0",
        "requests>=2.28.0",
        "pydantic>=2.0.0",
    ],
    python_requires=">=3.10",
    license="MIT",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
    ],
)
