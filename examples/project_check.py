"""One-epoch CPU check for the project page. Run from the repository root."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile

PROJECT = "MixupExplainer"
SEEDS = ["7", "17", "27"]


def prepare(root):
    """The predictor and graphs are already part of the release."""
    if not Path("MixupExplainer/ExplanationEvaluation/datasets").is_dir():
        raise SystemExit("Missing MixupExplainer datasets.")


def main():
    if not Path("run.py").is_file() or not Path("README.md").is_file():
        raise SystemExit(f"Run this script from the {PROJECT} repository root.")
    with tempfile.TemporaryDirectory(prefix="graph-check-") as tmp:
        root = Path(tmp)
        prepare(root)
        env = dict(
            os.environ,
            XAIG_DATA_DIR=tmp,
            XAIG_OUTPUT_DIR=tmp,
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            MPLBACKEND="Agg",
        )

        def run(*args):
            print("python run.py", *args, flush=True)
            subprocess.run([sys.executable, "run.py", *args], env=env, check=True)

        for method in ("pgexplainer", "mixuppgexplainer"):
            run(
                "explain",
                "--dataset",
                "ba2motifs",
                "--explainer",
                method,
                "--epochs",
                "1",
                "--limit",
                "24",
                "--seeds",
                *SEEDS,
            )


if __name__ == "__main__":
    main()
