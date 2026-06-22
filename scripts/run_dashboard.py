"""Convenience launcher for the Streamlit dashboard.

Usage:
    python scripts/run_dashboard.py
    # equivalent to: streamlit run src/airsentinel/dashboard/app.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
APP = REPO_ROOT / "src" / "airsentinel" / "dashboard" / "app.py"


def main() -> None:
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(APP)], check=True)


if __name__ == "__main__":
    main()
