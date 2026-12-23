import csv
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from re import escape

import pytest
from omegaconf import OmegaConf

from src.config import compose
from src.tuning import _in_search_space, _search_specs, tune


def _cli(action, *arguments, env=None):
    proc = subprocess.run(
        [sys.executable, "-m", f"src.{action}", *arguments],
        capture_output=True,
        text=True,
        env=env,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


@pytest.mark.parametrize(
    ("dataset", "max_seq_length"),
    [
        ("ml1m", 100),
        ("amazon_beauty", 50),
        ("amazon_clothing", 50),
        ("amazon_sports", 50),
        ("yambda50m_listens", 100),
        ("yambda50m_likes", 100),
        ("ml1m_filter", 100),
        ("amazon_beauty_filter", 50),
        ("amazon_clothing_filter", 50),
        ("amazon_sports_filter", 50),
        ("yambda_50m_listens_filter", 100),
    ],
)
def test_every_experiment_composes(dataset, max_seq_length):
    source = compose(config_name=f"{dataset}.dataset")
    assert source["dataset"]["name"] == dataset
    assert source["max_seq_length"] == max_seq_length
    models = (
        "random",
        "mostpopular",
        "itemknn",
        "puresvd",
        "lightgcn",
        "ultragcn",
        "sasrec",
        "sasrec_sce",
    )
    for model in models:
        cfg = compose(config_name=f"{dataset}.{model}")
        assert cfg["dataset"]["name"] == dataset
        assert cfg["model"]["name"] == model.removesuffix("_sce")
        assert cfg["max_seq_length"] == max_seq_length
        assert cfg["training"]["epochs"] == 1000 and cfg["training"]["patience"] == 100
        assert cfg["training"]["batch_size"] > 0
        assert not cfg.get("tuning", {}).get("space")
        if model not in {"random", "mostpopular"}:
            search = compose(config_name=f"{dataset}.tuning.{model}")
            assert search["dataset"] == cfg["dataset"] and search["model"] == cfg["model"]
            assert search["max_seq_length"] == max_seq_length
            assert search["training"] == cfg["training"]
            assert search["tuning"]["sampler"] == "tpe" and search["tuning"]["space"]
            assert search["tuning"]["parallel_mode"] is True
            if model in {"sasrec", "sasrec_sce"}:
                assert cfg["training"]["batch_size"] == 128
                assert search["tuning"]["enqueue_default"]
                resolved = OmegaConf.create(search)
                for key, spec in _search_specs(search["tuning"]["space"]):
                    assert _in_search_space(OmegaConf.select(resolved, key), spec), key


def test_sasrec_training_values_are_independent_of_the_search_space():
    preset = OmegaConf.load(Path(__file__).parents[1] / "configs/datasets/ml1m/sasrec.yaml")
    training = compose(config_name="ml1m.sasrec")
    assert compose(config_name="datasets.ml1m.sasrec") == training
    assert training["model"]["embedding_dim"] == preset.model.embedding_dim
    assert training["model"]["dropout"] == preset.model.dropout
    assert training["model"]["loss"]["name"] == "ce"
    assert training["training"]["learning_rate"] == preset.training.learning_rate
    assert training["training"]["batch_size"] == preset.training.batch_size
    with pytest.raises(ValueError, match="select a search preset"):
        tune(training)
    large = compose(["training.batch_size=1024"], config_name="ml1m.sasrec")
    assert large["training"]["batch_size"] == 1024
    smoke = compose(["runtime=cpu_smoke"], config_name="ml1m.sasrec")
    assert smoke["training"]["batch_size"] == 8 and smoke["max_seq_length"] == 16
    assert smoke["training"]["epochs"] == 2 and smoke["training"]["patience"] is None
    for dataset, choices in [("amazon_beauty", [8, 32, 64, 128]), ("ml1m", [64, 128])]:
        search = compose(config_name=f"{dataset}.tuning.sasrec")
        assert search["tuning"]["space"]["training"]["batch_size"]["choices"] == choices
    sce = compose(config_name="ml1m.sasrec_sce")
    assert sce["model"]["loss"]["name"] == "sce"
    assert sce["model"]["loss"]["n_buckets"] > 0


@pytest.mark.parametrize(
    ("base", "variant", "thresholds"),
    [
        ("ml1m", "ml1m_filter", (4, None)),
        ("amazon_beauty", "amazon_beauty_filter", (4, None)),
        ("amazon_clothing", "amazon_clothing_filter", (4, None)),
        ("amazon_sports", "amazon_sports_filter", (4, None)),
        ("yambda50m_listens", "yambda_50m_listens_filter", (None, 50)),
    ],
)
def test_filtered_presets_share_raw_inputs(base, variant, thresholds):
    base_config = compose(config_name=f"{base}.dataset")
    filtered = compose(config_name=f"{variant}.dataset")
    assert filtered["dataset"]["name"] == variant
    assert filtered["dataset"]["input_path"] == base_config["dataset"]["input_path"]
    assert filtered["dataset"]["path"] == f"data/global_temporal_split/{variant}"
    assert base_config["dataset"]["path"] == f"data/global_temporal_split/{base}"
    for key, threshold in zip(("min_rating", "listen_threshold"), thresholds, strict=True):
        assert base_config["preparation"][key] is None
        assert filtered["preparation"][key] == threshold
    training = compose(config_name=f"{variant}.sasrec")
    tuning = compose(config_name=f"{variant}.tuning.sasrec")
    assert training["dataset"] == tuning["dataset"] == filtered["dataset"]
    assert training["model"] == tuning["model"]
    assert tuning["tuning"]["space"]
    assert variant in training["run_name"]


@pytest.mark.parametrize("cutoff", [None, 5])
def test_filtered_preset_cli_accepts_config_dir_with_equals(tmp_path, cutoff):
    config_dir = tmp_path / "experiment=review"
    config_dir.mkdir()
    overrides = [] if cutoff is None else [f"preparation.min_rating={cutoff}"]
    stdout = _cli(
        "prepare",
        "--config-name=ml1m_filter.dataset",
        "--config-dir",
        str(config_dir),
        *overrides,
        "--cfg",
        "job",
        "--resolve",
    )
    resolved = OmegaConf.create(stdout)
    assert resolved.dataset.name == "ml1m_filter"
    assert resolved.preparation.min_rating == (4 if cutoff is None else cutoff)


def test_optuna_resume_and_export(make_config, tmp_path):
    cfg = make_config()
    cfg["training"]["epochs"] = 1
    preset = compose(
        ["tuning.space.model.dropout.high=0.4"], config_name="amazon_beauty.tuning.sasrec"
    )
    cfg["model"] = preset["model"]
    cfg["training"].update(
        batch_size=preset["training"]["batch_size"],
        learning_rate=preset["training"]["learning_rate"],
    )
    space = preset["tuning"]["space"]
    assert space["model"]["dropout"]["high"] == 0.4
    legacy_space = {
        f"{section}.{name}": spec
        for section, group in space.items()
        for name, spec in group.items()
    }
    cfg["tuning"].update(
        trials=1,
        parallel_mode=False,
        study_name="test_study",
        storage=f"sqlite:///{tmp_path}/study.db",
        pruning=False,
        space=legacy_space,
    )
    first = tune(cfg)
    resolved = OmegaConf.create(cfg)
    assert first["trials"][0]["params"] == {
        key: OmegaConf.select(resolved, key) for key in legacy_space
    }
    cfg["tuning"]["space"] = space
    second = tune(cfg)
    assert first["identity"] == second["identity"]
    assert len(first["trials"]) == 1 and len(second["trials"]) == 2
    assert first["trials"][0]["params"] != second["trials"][1]["params"]
    assert set(second["best_params"]) == set(legacy_space)
    exported = OmegaConf.load(second["best_config"])
    assert exported.model.loss.name == cfg["model"]["loss"]["name"]
    for key, value in second["best_params"].items():
        assert OmegaConf.select(exported, key) == value
    mismatch = deepcopy(cfg)
    mismatch["max_seq_length"] = 4

    with pytest.raises(ValueError, match="another experiment"):
        tune(mismatch)


@pytest.mark.skipif(sys.platform == "win32", reason="Parallel mode uses POSIX file locking")
def test_default_tpe_cli_continues_with_additional_workers(prepared, tmp_path, monkeypatch):
    dataset, _ = prepared
    monkeypatch.chdir(tmp_path)
    arguments = [
        "-cn",
        "ml1m.tuning.sasrec",
        "runtime=cpu_smoke",
        f"dataset.path={dataset.path}",
        "model.embedding_dim=32",
        "training.batch_size=128",
        "training.epochs=1",
        "training.max_batches=1",
        "tuning.study_name=shared",
    ]
    output = tmp_path / "optuna_outputs/shared"
    _cli("tune", *arguments, "tuning.trials=1")
    assert (output / "study.journal").is_file()
    first = json.loads((output / "study.json").read_text())
    assert [trial["number"] for trial in first["trials"]] == [0]
    command = [sys.executable, "-m", "src.tune", *arguments, "tuning.trials=2"]
    workers = [
        subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for _ in range(2)
    ]
    try:
        for worker in workers:
            stdout, stderr = worker.communicate(timeout=90)
            assert worker.returncode == 0, stdout + stderr
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.communicate()

    summary = json.loads((output / "study.json").read_text())
    assert [trial["number"] for trial in summary["trials"]] == [0, 1, 2, 3, 4]
    assert summary["trials"][0] == first["trials"][0]
    assert all(trial["state"] == "COMPLETE" for trial in summary["trials"])
    starting = summary["trials"][0]["params"]
    assert starting["model.embedding_dim"] == 32
    assert starting["training.batch_size"] == 128
    assert all(trial["params"] != starting for trial in summary["trials"][1:])

    best = OmegaConf.load(output / "best.yaml")
    assert best.output.dir == "outputs/sasrec_ml1m_seed42_tuned"
    for key, value in summary["best_params"].items():
        assert OmegaConf.select(best, key) == value
    with (output / "trials.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["number"] for row in rows] == ["0", "1", "2", "3", "4"]
    assert all((output / row["config_path"]).is_file() for row in rows)
    assert (output / "trial_0/best.pt").is_file()

    incompatible = subprocess.run(
        [sys.executable, "-m", "src.tune", *arguments, "max_seq_length=8", "tuning.trials=1"],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert incompatible.returncode != 0
    assert "Existing study belongs to another experiment" in incompatible.stderr


def test_tpe_skips_starting_config_outside_search_space(make_config):
    cfg = make_config("itemknn")
    cfg["tuning"].update(
        trials=1,
        space={"model.neighbors": {"type": "categorical", "choices": [1]}},
    )
    with pytest.warns(UserWarning, match=r"outside the search space: model\.neighbors"):
        result = tune(cfg)
    assert result["trials"][0]["params"] == {"model.neighbors": 1}


@pytest.mark.parametrize(
    "key", ["model.dropuot", "model.loss[name]", "training.validate", "max_seq_length"]
)
def test_tuning_rejects_invalid_parameters_before_loading_data(key):
    cfg = compose(["dataset.path=unused"], config_name="amazon_beauty.tuning.sasrec")
    cfg["tuning"]["space"] = {key: {"type": "categorical", "choices": [0.1]}}
    with pytest.raises(ValueError, match=escape(key)):
        tune(cfg)


def test_independent_cli_checkpoint_modes(prepared, tmp_path):
    dataset, _ = prepared
    run = tmp_path / "cli"

    _cli(
        "train",
        "-cn",
        "ml1m.sasrec",
        "runtime=cpu_smoke",
        f"dataset.path={dataset.path}",
        f"output.dir={run}",
        "training.epochs=1",
        "training.validate=false",
        "model.embedding_dim=8",
        "model.heads=2",
        "training.max_batches=1",
    )
    _cli("resume", f"checkpoint={run}/last.pt", "training.epochs=2")
    _cli(
        "evaluate",
        f"checkpoint={run}/last.pt",
        "runtime=cpu_smoke",
        "split=val",
        f"output.path={tmp_path}/val.json",
    )
    _cli(
        "finetune", f"checkpoint={run}/last.pt", f"output.dir={tmp_path}/fine", "training.epochs=1"
    )
    evaluated = json.loads((tmp_path / "val.json").read_text())
    assert evaluated["config"]["training"]["max_batches"] == 1
    assert evaluated["config"]["runtime"] == {"device": "cpu", "threads": 2}
    assert (tmp_path / "fine/last.pt").exists()
    _cli(
        "report",
        f"reporting.input_dir={tmp_path}",
        f"reporting.output_dir={tmp_path}/report",
        env={**os.environ, "MPLCONFIGDIR": str(tmp_path / "matplotlib")},
    )
    assert (tmp_path / "report/metrics.csv").exists()
    assert list((tmp_path / "report").glob("*.png"))


def test_dotted_grid_cli_exports_a_trainable_config(prepared, tmp_path, monkeypatch):
    dataset, _ = prepared
    monkeypatch.chdir(tmp_path)
    study_output = "outputs/sasrec_ml1m_seed42/tuning/parallel"
    study_path = tmp_path / study_output / "sasrec_grid"

    _cli(
        "tune",
        "--config-name=ml1m.tuning.sasrec_grid",
        "runtime=cpu_smoke",
        f"dataset.path={dataset.path}",
        f"output.dir={study_output}",
        "training.epochs=1",
        "training.max_batches=1",
        "model.embedding_dim=8",
        "model.heads=2",
        "tuning.study_name=sasrec_grid",
    )
    index = json.loads((study_path / "study.json").read_text())
    assert len(index["trials"]) == 4
    best = OmegaConf.load(study_path / "best.yaml")
    assert best.model.name == "sasrec"
    assert best.model.dropout == index["best_params"]["model.dropout"]
    assert best.training.learning_rate == index["best_params"]["training.learning_rate"]

    run = tmp_path / "retuned"
    _cli(
        "train",
        "--config-path",
        str(study_path),
        "--config-name",
        "best",
        "seed=43",
        f"output.dir={run}",
    )
    assert (run / "best.pt").is_file()
    config = OmegaConf.load(run / "config.yaml")
    assert config.seed == 43 and config.model.dropout == best.model.dropout


def test_grid_search_visits_configured_values(make_config, tmp_path):
    profile = compose(config_name="ml1m.tuning.sasrec_grid")["tuning"]
    assert profile["storage"] == "sqlite:///optuna_outputs/optuna.db"
    assert profile["space"] == {
        "training": {"learning_rate": {"type": "categorical", "choices": [0.001, 0.003]}},
        "model": {"dropout": {"type": "categorical", "choices": [0.1, 0.2]}},
    }

    cfg = make_config("itemknn", suffix="grid")
    cfg["tuning"].update(
        sampler="grid",
        trials=2,
        parallel_mode=False,
        storage=f"sqlite:///{tmp_path}/grid.db",
        pruning=False,
        space={"model.neighbors": {"type": "categorical", "choices": [1, 2]}},
    )
    result = tune(cfg)
    assert len(result["trials"]) == 2
    assert {trial["params"]["model.neighbors"] for trial in result["trials"]} == {1, 2}
    assert all(trial["state"] == "COMPLETE" for trial in result["trials"])
    assert tune(cfg)["trials"] == result["trials"]
