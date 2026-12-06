#!/usr/bin/env python3
"""
foldx_features.py
===========================================================================
Entry point for sensebert/foldx_features.py, which lives in the package because other
modules import its functions. Takes the same arguments.
"""
import runpy

if __name__ == "__main__":
    runpy.run_module("sensebert.foldx_features", run_name="__main__", alter_sys=True)
