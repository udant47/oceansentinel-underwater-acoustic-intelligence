"""Streamlit Community Cloud entrypoint for the OceanSentinel dashboard.

Thin wrapper only: it makes the ``src/`` package importable (Community Cloud does not ``pip install`` the
project) and runs the real entrypoint ``src/oceansentinel/dashboard/app.py`` unchanged. All dashboard
logic lives in that package; nothing is duplicated here. Paths are resolved relative to this file.

Deploy settings: branch ``main``, main file path ``deploy/streamlit_app.py``, Python 3.11. Dependencies are
read from ``deploy/requirements.txt`` (identical to ``requirements-cloud.txt``).

Local equivalent (full features)::

    .venv\Scripts\python -m streamlit run src/oceansentinel/dashboard/app.py
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

runpy.run_path(str(SRC / "oceansentinel" / "dashboard" / "app.py"), run_name="__main__")
