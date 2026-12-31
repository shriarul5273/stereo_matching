import json

import pytest
import torch

from stereo_matching import cli, compare, evaluate, profile_latency
from stereo_matching.evaluation import StereoEvaluator


def test_metrics_on_known_errors():
    target = torch.full((1, 4), 10.0)
    prediction = target + torch.tensor([[0.0, 1.5, 2.5, 4.0]])
    evaluator = StereoEvaluator()
    evaluator.update(prediction, target)
    result = evaluator.compute()
    assert result["epe"] == pytest.approx(2.0)
    assert (result["bad1"], result["bad2"], result["bad3"], result["d1"]) == (
        0.75,
        0.5,
        0.25,
        0.25,
    )


def test_evaluate_and_compare(tiny_model, stereo_dir):
    result = evaluate(
        tiny_model, "stereo_folder", dataset_root=str(stereo_dir), device="cpu"
    )
    assert result["n_samples"] == 3
    assert result["n_pixels"] == 3 * 48 * 64
    table = compare(
        [tiny_model, tiny_model],
        "stereo_folder",
        dataset_root=str(stereo_dir),
        num_samples=1,
    )
    assert len(table) == 2


def test_cli_evaluate(tiny_model, stereo_dir, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_load_model", lambda args: tiny_model)
    code = cli.main(
        [
            "--device",
            "cpu",
            "evaluate",
            "--model",
            "raft-stereo",
            "--dataset",
            "stereo_folder",
            "--data-root",
            str(stereo_dir),
            "--json",
        ]
    )
    assert code == 0
    assert json.loads(capsys.readouterr().out)["n_samples"] == 3


def test_profile_latency(tiny_model):
    result = profile_latency(
        tiny_model,
        input_height=32,
        input_width=32,
        num_warmup=0,
        num_runs=2,
        device="cpu",
    )
    assert result["fps"] > 0
    assert result["input_shape"] == (1, 3, 32, 32)
