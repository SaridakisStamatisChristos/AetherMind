"""Opt-in compiled backend; default installation remains pure Python."""
import os
from setuptools import Extension, setup

extensions = []
if os.environ.get("AETHERMIND_NATIVE") == "1":
    flags = ["/std:c++17", "/fp:strict"] if os.name == "nt" else ["-std=c++17", "-ffp-contract=off"]
    extensions.append(Extension("aethermind._native", ["src/aethermind/native.cpp"],
                                language="c++", extra_compile_args=flags))
setup(ext_modules=extensions)
