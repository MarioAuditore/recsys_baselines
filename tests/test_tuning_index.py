import csv
import json
from pathlib import Path

import optuna
import pytest

from src.data import PreparedDataset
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
    assert (original / "trial_0/best.pt").is_file()
    assert (repeated / "trial_0/best.pt").is_file()


def test_trial_index_records_failures_without_artifacts(make_config, monkeypatch):
    config = make_config("itemknn")
    config["tuning"].update(
        trials=1,
        parallel_mode=False,
        study_name="failed",
        storage=None,
        space={"model.neighbors": {"type": "categorical", "choices": [1]}},
    )

    def fail_training(config, epoch_callback=None, *, prepared_data=None):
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
                "failure": "test failure before writing artifacts",
                "config_path": "",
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
    config["tuning"].update(
        trials=1,
        parallel_mode=False,
        study_name="patience",
        storage=f"sqlite:///{tmp_path}/study.db",
        space={"model.embedding_dim": {"type": "categorical", "choices": [8]}},
    )

    def constant_validation(model, dataset, history, evaluation):
        return {"metrics": {evaluation["selection_metric"]: 0.5}}, 0.5

    def unexpected_prune(trial):
        pytest.fail("Only the training loop should decide when training stops")

    monkeypatch.setattr("src.training.runner._validate_epoch", constant_validation)
    monkeypatch.setattr(optuna.trial.Trial, "should_prune", unexpected_prune)

    result = tune(config)
    study = optuna.load_study(study_name=result["study"], storage=config["tuning"]["storage"])
    assert study.trials[0].state == optuna.trial.TrialState.COMPLETE
    assert study.trials[0].intermediate_values == {1: 0.5, 2: 0.5}
    assert result["best_value"] == 0.5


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
