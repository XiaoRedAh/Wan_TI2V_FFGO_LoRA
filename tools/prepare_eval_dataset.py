#!/usr/bin/env python3
import os
import subprocess
import sys

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
script_path = os.path.join(root_dir, "prepare_eval_dataset.py")

if not os.path.exists(script_path):
    raise FileNotFoundError(f"Missing script: {script_path}")

sys.exit(subprocess.call([sys.executable, script_path] + sys.argv[1:]))
