"""Run the packaged BA-2motifs checkpoint without writing a benchmark score."""

import pytest
import torch
from experiments.cli import parse_args
from experiments.runner import run, settings


@pytest.mark.parametrize("method", ["mixuppgexplainer", "mixupsftpgexplainer"])
def test_explain(method):
    torch.set_num_threads(1)
    config = settings(
        parse_args(
            ["explain", "--explainer", method, "--epochs", "1", "--limit", "4", "--seeds", "7"]
        )
    )
    (auc, std), _ = run(config)
    assert 0 <= auc <= 1 and std == 0
