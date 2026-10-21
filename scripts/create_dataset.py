#!/usr/bin/env python3
"""
create_dataset.py
===========================================================================
Entry point for sensebert/create_dataset.py, which lives in the package because other
modules import its functions. Takes the same arguments.
"""
import runpy

if __name__ == "__main__":
    runpy.run_module("sensebert.create_dataset", run_name="__main__", alter_sys=True)
