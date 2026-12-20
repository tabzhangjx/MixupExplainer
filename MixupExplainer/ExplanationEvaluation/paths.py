"""Bundled inputs and run outputs do not depend on the working directory."""

import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
OUTPUT_ROOT = (
    PACKAGE.parents[1] / Path(os.environ.get("XAIG_OUTPUT_DIR") or "outputs").expanduser()
).resolve()
