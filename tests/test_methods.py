import pytest
import torch
from experiments.cli import parse_args
from experiments.runner import run, settings


def test_mislabeled_config_is_rejected():
    with pytest.raises(ValueError, match="would load GNN"):
        settings(parse_args(["explain", "--dataset", "mutag", "--explainer", "mixuppgexplainer"]))


def test_node_predictor(tmp_path, monkeypatch):
    from ExplanationEvaluation.tasks import training

    monkeypatch.setattr(training, "OUTPUT_ROOT", tmp_path)
    torch.set_num_threads(1)
    run(settings(parse_args(["train", "--epochs", "1", "--dataset", "bashapes"])))
    path = tmp_path / "checkpoints/GNN/syn1/best_model"
    assert 0 <= torch.load(path, weights_only=True)["val_acc"] <= 1
