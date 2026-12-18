"""Run the four analyses in order: every figure and number of the report.

    python code/run_all.py            # uses the cached skew of every expiry (fast, ~1 min)
    python code/run_all.py --fresh    # recomputes everything from the raw data (a few minutes)
"""
import subprocess
import sys
from pathlib import Path

from config import POINTS_FILE, POINTS_FILE_ROBUST

HERE = Path(__file__).resolve().parent
SCRIPTS = ["theory_figures.py", "realized_vol.py", "option_skew.py", "benchmarks.py"]

if __name__ == "__main__":
    if "--fresh" in sys.argv:
        for cache in (POINTS_FILE, POINTS_FILE_ROBUST):
            if cache.exists():
                cache.unlink()
    for script in SCRIPTS:
        print(f"--- {script}", flush=True)
        subprocess.run([sys.executable, str(HERE / script)], cwd=HERE, check=True)
    print("done: figures in figures/, numbers in results/")
