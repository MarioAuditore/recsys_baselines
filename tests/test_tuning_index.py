import csv
import json
from pathlib import Path

import optuna
import pytest
import torch
from optuna.artifacts import get_all_artifact_meta

from src.data import PreparedDataset
from src.evaluation import evaluate_model
from src.tuning import tune


def test_trial_index_links_to_trials_across_output_directories(make_config, tmp_path, trial_clock):
    config = make_config("itemknn")
    config["tuning"].update(
        sampler="grid",
        trials=2,
        timeout=1,
        parallel_mode=False,
        storage=f"sqlite:///{tmp_path}/study.db",
        space={"model.neighbors": {"type": "categorical", "choices": [1, 2]}},
    )

    first = tune(config)
    original = Path(first["best_config"]).parent
    with (original / "trials.csv").open(newline="") as stream:
        assert [Path(row["config_path"]) for row in csv.DictReader(stream)] == [
            Path("trial_0/config.yaml")
        ]

    config["output"]["dir"] = str(tmp_path / "resumed")
    second = tune(config)
    resumed = Path(second["best_config"]).parent
    with (resumed / "trials.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))

    assert len(records) == 2
    for record, trial in zip(records, second["trials"], strict=True):
        assert record["number"] == str(trial["number"])
        assert record["state"] == trial["state"] == "COMPLETE"
        assert float(record["value"]) == trial["value"]
        assert int(record["model.neighbors"]) == trial["params"]["model.neighbors"]
    assert Path(records[0]["config_path"]) == original / "trial_0/config.yaml"
    assert Path(records[1]["config_path"]) == Path("trial_1/config.yaml")


def test_repeated_in_memory_study_preserves_previous_run(make_config):
    config = make_config("itemknn")
    config["tuning"].update(
        sampler="grid",
        trials=1,
        parallel_mode=False,
        study_name="repeated",
        storage=None,
        space={"model.neighbors": {"type": "categorical", "choices": [1]}},
    )

    original = Path(tune(config)["best_config"]).parent
    saved_index = (original / "trials.csv").read_bytes()
    repeated = Path(tune(config)["best_config"]).parent

    assert original.name == "repeated"
    assert repeated.parent == original.parent
    assert repeated != original
    assert (original / "trials.csv").read_bytes() == saved_index
    assert (original / "trial_0/config.yaml").is_file()
    assert (repeated / "trial_0/config.yaml").is_file()


def test_trial_index_records_failures_without_artifacts(make_config, monkeypatch):
    config = make_config("itemknn")
    config["tuning"].update(
        trials=1,
        parallel_mode=False,
        study_name="failed",
        storage=None,
        space={"model.neighbors": {"type": "categorical", "choices": [1]}},
    )

    def fail_training(*args, **kwargs):
        raise RuntimeError("test failure before writing artifacts")

    monkeypatch.setattr("src.tuning.run_training", fail_training)
    with pytest.raises(ValueError, match="Study has no completed trials"):
        tune(config)

    index = Path(config["output"]["dir"]) / "tuning/failed/trials.csv"
    saved = json.loads(index.with_name("study.json").read_text())
    assert saved["trials"][0]["failure"] == "test failure before writing artifacts"
    with index.open(newline="") as stream:
        assert list(csv.DictReader(stream)) == [
            {
                "number": "0",
                "state": "FAIL",
                "value": "",
                "best_epoch": "",
                "failure": "test failure before writing artifacts",
                "config_path": "",
                "validation_artifact_id": "",
                "model.neighbors": "1",
            }
        ]


def test_grid_keeps_valid_trials_and_builds_history_once(make_config, monkeypatch):
    config = make_config()
    config["training"]["epochs"] = 1
    config["tuning"].update(
        sampler="grid",
        trials=3,
        space={"model.embedding_dim": {"type": "categorical", "choices": [7, 8, 10]}},
    )
    original = PreparedDataset.history
    calls = []

    def build_history(dataset, *options):
        calls.append(dataset)
        return original(dataset, *options)

    monkeypatch.setattr(PreparedDataset, "history", build_history)
    result = tune(config)

    assert len(calls) == 1
    index = Path(result["best_config"]).with_name("trials.csv")
    with index.open(newline="") as stream:
        rows = {int(row["model.embedding_dim"]): row for row in csv.DictReader(stream)}
    assert rows[7]["state"] == "FAIL"
    assert rows[7]["failure"] == "embedding_dim must be divisible by heads"
    assert rows[8]["state"] == rows[10]["state"] == "COMPLETE"


def test_tuning_uses_training_patience_and_reports_validation(make_config, monkeypatch, tmp_path):
    config = make_config()
    config["training"].update(epochs=5, patience=1)
    config["evaluation"]["selection_metric"] = "recall@1"
    config["tuning"].update(
        trials=1,
        parallel_mode=False,
        study_name="patience",
        storage=f"sqlite:///{tmp_path}/study.db",
        space={"model.embedding_dim": {"type": "categorical", "choices": [8]}},
    )

    states = []
    full_evaluations = []

    def constant_validation(model, dataset, history, split, evaluation):
        states.append(next(model.parameters()).detach().clone())
        return 0.5

    def evaluate_best(model, dataset, history, split, evaluation):
        assert len(states) == 2
        assert not torch.equal(states[0], states[1])
        torch.testing.assert_close(next(model.parameters()), states[0], rtol=0, atol=0)
        full_evaluations.append(split)
        return evaluate_model(model, dataset, history, split, evaluation)

    def unexpected_prune(trial):
        pytest.fail("Only the training loop should decide when training stops")

    monkeypatch.setattr("src.training.runner.evaluate_selection_metric", constant_validation)
    monkeypatch.setattr("src.training.runner.evaluate_model", evaluate_best)
    monkeypatch.setattr(optuna.trial.Trial, "should_prune", unexpected_prune)

    result = tune(config)
    storage = optuna.storages.RDBStorage(config["tuning"]["storage"])
    study = optuna.load_study(study_name=result["study"], storage=storage)
    [trial] = study.trials
    assert trial.state == optuna.trial.TrialState.COMPLETE
    assert trial.intermediate_values == {1: 0.5, 2: 0.5}
    assert result["best_value"] == 0.5
    assert full_evaluations == ["val"]
    output = Path(result["best_config"]).with_name("trial_0")
    rows = [json.loads(row) for row in (output / "validation.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in rows] == [1, 2]
    assert all(row["validation"] == {"metrics": {"recall@1": 0.5}} for row in rows)
    [artifact] = get_all_artifact_meta(trial, storage=storage)
    assert artifact.filename == "trial_0_validation.json"
    assert artifact.artifact_id == trial.user_attrs["validation_artifact_id"]
    saved = json.loads((tmp_path / "artifacts" / artifact.artifact_id).read_text())
    metrics = saved["metrics"]
    assert saved["eval_split"] == "val"
    assert saved["best_epoch"] == trial.user_attrs["best_epoch"] == 1
    assert result["trials"][0]["validation_metrics"] == metrics
    assert all(trial.user_attrs[f"val_{name}"] == value for name, value in metrics.items())
    for name, bucket in saved["buckets"]["groups"].items():
        assert trial.user_attrs[f"validation_bucket_{name}"] == bucket["metrics"]
    assert not list(output.glob("*.pt"))

    with (output.parent / "trials.csv").open(newline="") as stream:
        [record] = csv.DictReader(stream)
    assert record["best_epoch"] == "1"
    assert record["validation_artifact_id"] == artifact.artifact_id
    assert all(float(record[f"val_{name}"]) == value for name, value in metrics.items())


def test_missing_validation_data_aborts_before_tuning_trials(make_config):
    config = make_config()
    config["tuning"].update(
        sampler="grid",
        space={"model.embedding_dim": {"type": "categorical", "choices": [7, 8]}},
    )
    Path(config["dataset"]["path"], "val.csv").unlink()
    with pytest.raises(FileNotFoundError, match="val.csv"):
        tune(config)
    assert not Path(config["output"]["dir"]).exists()
