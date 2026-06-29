"""Run every figure script and write all PNGs into figures/.

Usage:
    python generate_all.py
"""
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = sorted(glob.glob(os.path.join(HERE, "scripts", "[0-9]*.py")))


def main():
    print(f"Generating figures with {len(SCRIPTS)} scripts...\n")
    failures = []
    for script in SCRIPTS:
        name = os.path.basename(script)
        print(f"[{name}]")
        result = subprocess.run([sys.executable, script])
        if result.returncode != 0:
            failures.append(name)
        print()
    if failures:
        print("FAILED:", ", ".join(failures))
        sys.exit(1)
    print("All figures generated into figures/.")


if __name__ == "__main__":
    main()
