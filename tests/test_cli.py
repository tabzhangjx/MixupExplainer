"""Configuration checks work without a downloaded benchmark."""

import json

import pytest
from experiments.cli import main, parse_args


def test_preview(capsys):
    main(["explain", "--dry-run", "--seeds", "3", "7", "--epochs", "1"])
    options = json.loads(capsys.readouterr().out)
    assert options["seeds"] == [3, 7]
    assert options["epochs"] == 1


@pytest.mark.parametrize(
    "args",
    [["train", "--epochs", "0"], ["explain", "--seeds", "-1"], ["explain", "--seeds", "7", "7"]],
)
def test_invalid_args(args):
    with pytest.raises(SystemExit):
        parse_args(args)
