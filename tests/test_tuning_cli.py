import csv
import json
import os
import signal
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path
from re import escape
from textwrap import dedent

import pytest
from omegaconf import OmegaConf
from optuna import load_study
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState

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


def test_external_model_cli_train_resume_evaluate_and_tune(prepared, tmp_path):
    dataset, _ = prepared
    target = "research_recommenders.TrainablePopularity"
    (tmp_path / "research_recommenders.py").write_text(
        dedent("""
        import torch


        class TrainablePopularity(torch.nn.Module):
            def __init__(self, history, config):
                super().__init__()
                assert "_target_" not in config
                self.scale = config["scale"]
                self.item_scores = torch.nn.Parameter(torch.zeros(history.n_items))

            def training_batches(self, history, batch_size, target_start=None, *, target_mask=None):
                items = history.events.item_id.to_numpy()[:batch_size]
                yield (torch.as_tensor(items, device=self.item_scores.device),)

            def loss(self, items):
                return -(self.scale * self.item_scores).log_softmax(dim=0)[items].mean()

            def prepare_scoring(self, history):
                self.eval()

            def encode(self, users, history):
                return users

            def score(self, users, items):
                return self.item_scores[items].expand(len(users), -1)
    """)
    )
    (tmp_path / "external_model.yaml").write_text(
        dedent(f"""
        defaults:
          - /datasets/ml1m/dataset
          - /execution
          - /optuna: tpe
          - _self_
        model:
          name: trainable_popularity
          _target_: {target}
          scale: 1.0
          loss:
            name: ce
        tuning:
          space:
            model:
              scale:
                type: categorical
                choices: [0.5]
    """)
    )
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, (str(tmp_path), os.getenv("PYTHONPATH")))),
    }
    run = tmp_path / "run"
    arguments = (
        "--config-dir",
        str(tmp_path),
        "-cn",
        "external_model",
        "runtime=cpu_smoke",
        f"dataset.path={dataset.path}",
        "training.epochs=1",
        "training.max_batches=1",
    )
    _cli("train", *arguments, f"output.dir={run}", env=env)
    assert OmegaConf.load(run / "config.yaml").model._target_ == target

    checkpoint = run / "last.pt"
    _cli("resume", f"checkpoint={checkpoint}", "training.epochs=2", env=env)
    epochs = [
        json.loads(row)["epoch"] for row in (run / "validation.jsonl").read_text().splitlines()
    ]
    assert epochs == [1, 2]

    result_path = tmp_path / "result.json"
    _cli("evaluate", f"checkpoint={checkpoint}", f"output.path={result_path}", env=env)
    result = json.loads(result_path.read_text())
    assert result["checkpoint_epoch"] == 2
    assert result["config"]["model"]["_target_"] == target
    assert result["support"]["n_queries"] > 0

    studies = tmp_path / "studies"
    _cli(
        "tune",
        *arguments,
        f"output.dir={studies}",
        "tuning.study_name=external",
        "tuning.trials=1",
        "tuning.parallel_mode=false",
        "tuning.storage=null",
        "tuning.enqueue_default=false",
        env=env,
    )
    study = studies / "tuning" / "external"
    summary = json.loads((study / "study.json").read_text())
    assert summary["best_params"] == {"model.scale": 0.5}
    best = OmegaConf.load(study / "best.yaml")
    assert best.model._target_ == target
    assert best.model.scale == 0.5


@pytest.mark.parametrize(
    ("dataset", "max_seq_length", "sasrec_loss"),
    [
        ("ml1m", 100, "ce"),
        ("amazon_beauty", 50, "sce"),
        ("amazon_clothing", 50, "sce"),
        ("amazon_sports", 50, "ce"),
        ("yambda50m_listens", 100, "sce"),
        ("yambda50m_likes", 100, "sce"),
        ("ml1m_filter", 100, "ce"),
        ("amazon_beauty_filter", 50, "sce"),
        ("amazon_clothing_filter", 50, "sce"),
        ("amazon_sports_filter", 50, "ce"),
        ("yambda_50m_listens_filter", 100, "sce"),
    ],
)
def test_every_experiment_composes(dataset, max_seq_length, sasrec_loss):
    source = compose(config_name=f"{dataset}.dataset")
    general = OmegaConf.load(Path(__file__).parents[1] / "configs/general.yaml")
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
    )
    for model in models:
        cfg = compose(config_name=f"{dataset}.{model}")
        assert cfg["dataset"]["name"] == dataset
        assert cfg["model"]["name"] == model
        assert cfg["max_seq_length"] == max_seq_length
        assert cfg["training"]["epochs"] == 1000 and cfg["training"]["patience"] == 100
        assert cfg["training"]["batch_size"] == general.training.batch_size
        assert not cfg.get("tuning", {}).get("space")
        if model not in {"random", "mostpopular"}:
            search = compose(config_name=f"{dataset}.tuning.{model}")
            assert search["dataset"] == cfg["dataset"] and search["model"] == cfg["model"]
            assert search["max_seq_length"] == max_seq_length
            assert search["training"] == cfg["training"]
            assert search["tuning"]["sampler"] == "tpe" and search["tuning"]["space"]
            assert search["tuning"]["parallel_mode"] is True
            leaf = OmegaConf.load(
                Path(__file__).parents[1] / "configs" / "datasets" / dataset / f"{model}.yaml"
            )
            if cfg["model"]["loss"] is not None:
                assert leaf.model.loss == cfg["model"]["loss"]
            resolved = OmegaConf.create(search)
            for key, _ in _search_specs(search["tuning"]["space"]):
                assert OmegaConf.select(leaf, key, default=object()) == OmegaConf.select(
                    resolved, key
                ), key
            if model == "sasrec":
                assert cfg["model"]["loss"]["name"] == sasrec_loss
                tuning = search["tuning"]
                assert tuning["enqueue_default"]
                assert set(tuning["space"]["training"]) == {"learning_rate"}
                spaces = [tuning["space"]]
                if sasrec_loss == "sce":
                    spaces.append(tuning["sce_space"])
                for space in spaces:
                    for key, spec in _search_specs(space):
                        assert _in_search_space(OmegaConf.select(resolved, key), spec), key


def test_sasrec_training_values_are_independent_of_the_search_space():
    preset = OmegaConf.load(Path(__file__).parents[1] / "configs/datasets/ml1m/sasrec.yaml")
    training = compose(config_name="ml1m.sasrec")
    assert compose(config_name="datasets.ml1m.sasrec") == training
    assert training["model"]["embedding_dim"] == preset.model.embedding_dim
    assert training["model"]["dropout"] == preset.model.dropout
    assert training["model"]["loss"] == {"name": "ce"}
    assert training["training"]["learning_rate"] == preset.training.learning_rate
    general = OmegaConf.load(Path(__file__).parents[1] / "configs/general.yaml")
    assert training["training"]["batch_size"] == general.training.batch_size
    with pytest.raises(ValueError, match="select a search preset"):
        tune(training)
    large = compose(["training.batch_size=1024"], config_name="ml1m.sasrec")
    assert large["training"]["batch_size"] == 1024
    smoke = compose(["runtime=cpu_smoke"], config_name="ml1m.sasrec")
    assert smoke["training"]["batch_size"] == 8 and smoke["max_seq_length"] == 16
    assert smoke["training"]["epochs"] == 2 and smoke["training"]["patience"] is None
    search = compose(["training.batch_size=1024"], config_name="amazon_beauty.tuning.sasrec")
    assert search["training"]["batch_size"] == 1024
    assert "batch_size" not in search["tuning"]["space"]["training"]
    sce = compose(config_name="yambda50m_listens.sasrec")
    assert sce["model"]["loss"] == {
        "name": "sce",
        "n_buckets": 202,
        "bucket_size_x": 202,
        "bucket_size_y": 256,
        "mix_x": False,
    }


@pytest.mark.parametrize(("dataset_name", "use_sce"), [("amazon_beauty", True), ("ml1m", False)])
def test_sasrec_tpe_tunes_loss_when_using_sce(prepared, tmp_path, dataset_name, use_sce):
    dataset, _ = prepared
    config = compose(
        [
            "runtime=cpu_smoke",
            "training.epochs=1",
            "training.max_batches=1",
            "tuning.parallel_mode=false",
            "tuning.storage=null",
            "tuning.trials=2",
        ],
        config_name=f"{dataset_name}.tuning.sasrec",
    )
    config["dataset"]["path"] = str(dataset.path)
    config["output"]["dir"] = str(tmp_path / "study")
    result = tune(config)
    tuning = config["tuning"]
    expected = dict(_search_specs(tuning["space"]))
    if use_sce:
        expected.update(_search_specs(tuning["sce_space"]))
        assert expected["model.loss.n_buckets"]["choices"] == [117, 202]
        assert result["trials"][0]["params"]["model.loss.n_buckets"] == 202
    assert len(result["trials"]) == 2
    for trial in result["trials"]:
        assert trial["state"] == "COMPLETE"
        assert trial["params"].keys() == expected.keys()
        assert all(_in_search_space(value, expected[key]) for key, value in trial["params"].items())
    exported = OmegaConf.load(result["best_config"])
    for key, value in result["best_params"].items():
        assert OmegaConf.select(exported, key) == value
    assert exported.model.loss.name == config["model"]["loss"]["name"]
    if use_sce:
        assert exported.model.loss.n_buckets == exported.model.loss.bucket_size_x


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


def test_optuna_resume_and_export(make_config, tmp_path, monkeypatch, trial_clock):
    startup_counts = []

    class RecordingTPE(TPESampler):
        def __init__(self, *, n_startup_trials=10, **kwargs):
            startup_counts.append(n_startup_trials)
            super().__init__(n_startup_trials=n_startup_trials, **kwargs)

    monkeypatch.setattr("src.tuning.optuna.samplers.TPESampler", RecordingTPE)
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
        trials=2,
        timeout=1,
        parallel_mode=False,
        study_name="test_study",
        storage=f"sqlite:///{tmp_path}/study.db",
        space=legacy_space,
    )
    first = tune(cfg)
    resolved = OmegaConf.create(cfg)
    assert first["trials"][0]["params"] == {
        key: OmegaConf.select(resolved, key) for key in legacy_space
    }
    cfg["tuning"]["space"] = space
    second = tune(cfg)
    assert startup_counts == [100, 100, 100]
    assert first["identity"] == second["identity"]
    assert first["trial_limit"] == second["trial_limit"] == 2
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
def test_parallel_tpe_cli_respects_study_budget(prepared, tmp_path, monkeypatch):
    dataset, _ = prepared
    monkeypatch.chdir(tmp_path)
    arguments = [
        "-cn",
        "ml1m.tuning.sasrec",
        "runtime=cpu_smoke",
        f"dataset.path={dataset.path}",
        "model.embedding_dim=32",
        "training.batch_size=512",
        "training.epochs=1",
        "training.max_batches=1",
        "tuning.study_name=shared",
        "tuning.trials=5",
    ]
    output = tmp_path / "optuna_outputs/shared"
    _cli("tune", *arguments, "tuning.timeout=0")
    assert (output / "study.journal").is_file()
    first = json.loads((output / "study.json").read_text())
    assert first["trial_limit"] == 5
    assert [(trial["number"], trial["state"]) for trial in first["trials"]] == [(0, "WAITING")]
    command = [sys.executable, "-m", "src.tune", *arguments]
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
    assert summary["trial_limit"] == 5
    assert all(trial["state"] == "COMPLETE" for trial in summary["trials"])
    starting = summary["trials"][0]["params"]
    assert starting["model.embedding_dim"] == 32
    assert "training.batch_size" not in starting
    assert all(trial["params"] != starting for trial in summary["trials"][1:])

    best = OmegaConf.load(output / "best.yaml")
    assert best.output.dir == "outputs/sasrec_ml1m_seed42_tuned"
    for key, value in summary["best_params"].items():
        assert OmegaConf.select(best, key) == value
    with (output / "trials.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["number"] for row in rows] == ["0", "1", "2", "3", "4"]
    assert all(
        OmegaConf.load(output / row["config_path"]).training.batch_size == 512 for row in rows
    )
    assert not list(output.glob("trial_*/*.pt"))
    trial_summary = json.loads((output / "trial_0/summary.json").read_text())
    assert trial_summary["best_checkpoint"] is None
    assert trial_summary["last_checkpoint"] is None
    artifact_id = summary["trials"][0]["validation_artifact_id"]
    validation = json.loads((output / "artifacts" / artifact_id).read_text())
    assert validation["eval_split"] == "val"
    assert validation["best_epoch"] == trial_summary["best_epoch"]
    assert validation["metrics"][best.evaluation.selection_metric] == trial_summary["best_value"]
    assert summary["trials"][0]["validation_metrics"] == validation["metrics"]
    assert len(list((output / "artifacts").iterdir())) == len(rows)

    _cli("tune", *arguments)
    resumed = json.loads((output / "study.json").read_text())
    assert resumed == summary

    different_limit = subprocess.run(
        [*command, "tuning.trials=6"], capture_output=True, text=True, timeout=90
    )
    assert different_limit.returncode != 0
    assert "Existing study has a trial limit of 5" in different_limit.stderr

    incompatible = subprocess.run(
        [*command, "max_seq_length=8"],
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


@pytest.mark.skipif(sys.platform == "win32", reason="Parallel mode uses POSIX file locking")
def test_tuning_sigterm_finalizes_active_trial(prepared, tmp_path):
    dataset, _ = prepared
    output = tmp_path / "interrupted"
    command = [
        sys.executable,
        "-m",
        "src.tune",
        "-cn",
        "ml1m.tuning.sasrec",
        "runtime=cpu_smoke",
        f"dataset.path={dataset.path}",
        f"output.dir={tmp_path}",
        "model.embedding_dim=32",
        "training.batch_size=64",
        "training.epochs=1000",
        "training.max_batches=1",
        "tuning.study_name=interrupted",
        "tuning.trials=1",
    ]
    worker = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        started = output / "trial_0/validation.jsonl"
        deadline = time.monotonic() + 30
        while not started.is_file() and worker.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert started.is_file(), "The tuning worker did not start training"
        worker.terminate()
        stdout, stderr = worker.communicate(timeout=30)
        assert worker.returncode == 128 + signal.SIGTERM, stdout + stderr
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.communicate()

    storage = JournalStorage(JournalFileBackend(str(output / "study.journal")))
    study = load_study(study_name="interrupted", storage=storage)
    assert [trial.state for trial in study.trials] == [TrialState.FAIL]


@pytest.mark.parametrize(
    "key",
    [
        "model.dropuot",
        "model.loss[name]",
        "model.loss.bucket_size_x",
        "model._target_",
        "training.validate",
        "max_seq_length",
    ],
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


def test_dotted_tuning_cli_exports_a_trainable_config(prepared, tmp_path, monkeypatch):
    dataset, _ = prepared
    monkeypatch.chdir(tmp_path)
    study_output = "custom_studies"
    study_path = tmp_path / study_output / "sasrec_joint"

    _cli(
        "tune",
        "--config-name=amazon_beauty.tuning.sasrec",
        "runtime=cpu_smoke",
        f"dataset.path={dataset.path}",
        f"output.dir={study_output}",
        "training.epochs=1",
        "training.max_batches=1",
        "tuning.trials=2",
        "tuning.study_name=sasrec_joint",
        "tuning.enqueue_default=false",
        "tuning.sce_space.model.loss.n_buckets.choices=[117]",
    )
    index = json.loads((study_path / "study.json").read_text())
    assert len(index["trials"]) == 2
    best = OmegaConf.load(study_path / "best.yaml")
    assert best.model.name == "sasrec"
    assert best.model.loss.name == "sce"
    assert best.model.loss.n_buckets == best.model.loss.bucket_size_x == 117
    with (study_path / "trials.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            trial = OmegaConf.load(study_path / row["config_path"])
            assert (
                trial.model.loss.n_buckets
                == trial.model.loss.bucket_size_x
                == int(row["model.loss.n_buckets"])
            )
    assert best.model.loss.bucket_size_y == index["best_params"]["model.loss.bucket_size_y"]
    assert best.model.loss.mix_x == index["best_params"]["model.loss.mix_x"]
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
    assert config.seed == 43 and config.model == best.model
    result_path = tmp_path / "retuned_test.json"
    _cli("evaluate", f"checkpoint={run / 'best.pt'}", f"output.path={result_path}")
    result = json.loads(result_path.read_text())
    assert result["eval_split"] == "test"
    assert result["metrics"].keys() == {
        f"{metric}@{k}"
        for metric in ("recall", "ndcg", "coverage", "arp")
        for k in best.evaluation.ks
    }
    assert result["buckets"]["groups"]


def test_grid_search_visits_configured_values(make_config, tmp_path):
    cfg = make_config("itemknn", suffix="grid")
    cfg["tuning"].update(
        sampler="grid",
        trials=2,
        parallel_mode=False,
        storage=f"sqlite:///{tmp_path}/grid.db",
        space={"model.neighbors": {"type": "categorical", "choices": [1, 2]}},
    )
    result = tune(cfg)
    assert len(result["trials"]) == 2
    assert {trial["params"]["model.neighbors"] for trial in result["trials"]} == {1, 2}
    assert all(trial["state"] == "COMPLETE" for trial in result["trials"])
    assert tune(cfg)["trials"] == result["trials"]
