"""Command-line entry point. See README.md for examples."""

import sys
from pathlib import Path

# Preserve the original ExplanationEvaluation imports used in the notebooks.
sys.path.insert(0, str(Path(__file__).resolve().parent / "MixupExplainer"))
from experiments.cli import main

if __name__ == "__main__":
    main()
