import csv
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from src.artifacts import read_json, write_json
from src.data import prepare
from src.reporting import aggregate, confidence_interval, report
from src.training import evaluate_checkpoint, run_training
from src.training.checkpoints import load_checkpoint, save_checkpoint


def test_training_progress_shows_loss_and_validation_ndcg(make_config, capsys):
    config = make_config()
    config["training"]["epochs"] = 1
    config["evaluation"]["selection_metric"] = "recall@3"
    summary = run_training(config)
    journal = Path(summary["last_checkpoint"]).with_name("validation.jsonl")
    epoch = json.loads(journal.read_text())

    progress = capsys.readouterr().err
    assert "1/1" in progress
    assert f"loss={epoch['loss']:.5f}" in progress
    assert f"val_ndcg@3={epoch['validation']['metrics']['ndcg@3']:.5f}" in progress


def test_resume_matches_uninterrupted(make_config):
    full = make_config(suffix="full")
    full["training"]["validate"] = False
    run_training(full)
    partial = make_config(suffix="partial")
    partial["training"].update(epochs=1, validate=False)
    first = run_training(partial)
    partial["checkpoint"] = first["best_checkpoint"]
    with pytest.raises(ValueError, match="Resume requires last.pt"):
        run_training(partial, "resume")
    partial["checkpoint"] = first["last_checkpoint"]
    journal = Path(first["last_checkpoint"]).with_name("validation.jsonl")
    # Simulate an interruption after logging epoch 2 but before publishing the checkpoint.
    with journal.open("a") as stream:
        stream.write('{"epoch": 2}\n')
    partial["training"]["epochs"] = 2
    run_training(partial, "resume")
    assert [json.loads(line)["epoch"] for line in journal.read_text().splitlines()] == [1, 2]
    a = load_checkpoint(full["output"]["dir"] + "/last.pt")
    b = load_checkpoint(partial["checkpoint"])
    for key in a["model_state"]:
        torch.testing.assert_close(a["model_state"][key], b["model_state"][key], rtol=0, atol=0)
    assert a["global_step"] == b["global_step"]


def test_legacy_sasrec_checkpoint_keeps_its_scoring_context(make_config, monkeypatch):
    config = make_config()
    config["training"]["epochs"] = 1
    config["checkpoint"] = run_training(config)["best_checkpoint"]
    checkpoint = load_checkpoint(config["checkpoint"])
    assert checkpoint.pop("context_length") == config["max_seq_length"]
    checkpoint.pop("sasrec_window_version")
    save_checkpoint(config["checkpoint"], checkpoint)

    from src.training import checkpoint_evaluation

    evaluate = checkpoint_evaluation.evaluate_model

    def score(model, *args):
        assert model.context_length == config["max_seq_length"] - 1
        return evaluate(model, *args)

    monkeypatch.setattr(checkpoint_evaluation, "evaluate_model", score)
    record = evaluate_checkpoint(config)
    assert record.pop("sasrec_context") == {
        "training_window_version": None,
        "evaluation_context_length": config["max_seq_length"] - 1,
    }
    write_json(config["output"]["path"], record, overwrite=True)
    assert evaluate_checkpoint(config) == record


def test_sasrec_selected_by_target_keeps_its_report_context(make_config):
    config = make_config()
    config["model"].update(name="experimental_sasrec", _target_="src.models.sasrec.SASRec")
    config["training"]["epochs"] = 1
    config["checkpoint"] = run_training(config)["best_checkpoint"]
    record = evaluate_checkpoint(config)

    assert record["model"] == "experimental_sasrec"
    assert record["sasrec_context"]["evaluation_context_length"] == config["max_seq_length"]
    [group] = aggregate([record])
    assert group["definition"]["sasrec_context"] == record["sasrec_context"]


@pytest.mark.parametrize("hard_links", [True, False])
def test_resume_restores_best_after_interrupted_publication(make_config, monkeypatch, hard_links):
    config = make_config()
    config["training"]["epochs"] = 1
    objectives = iter([0.8, 0.4])
    serialized = []

    def validate(model, dataset, history, evaluation, *, selection_only):
        objective = next(objectives)
        return {"metrics": {evaluation["selection_metric"]: objective}}, objective

    def save(path, payload):
        serialized.append(path.name)
        save_checkpoint(path, payload)

    if not hard_links:

        def unsupported(self, source):
            raise OSError("Hard links unavailable")

        monkeypatch.setattr(Path, "hardlink_to", unsupported)
    monkeypatch.setattr("src.training.runner._validate_epoch", validate)
    monkeypatch.setattr("src.training.runner.save_checkpoint", save)
    first = run_training(config)
    best = Path(first["best_checkpoint"])
    best.unlink()
    config["checkpoint"] = first["last_checkpoint"]
    config["training"]["epochs"] = 2

    resumed = run_training(config, "resume")

    assert load_checkpoint(best)["epoch"] == 1
    assert load_checkpoint(resumed["last_checkpoint"])["epoch"] == 2
    assert serialized == ["last.pt", "last.pt"]


@pytest.mark.parametrize("relocation", ["legacy", "flattened"])
def test_checkpoints_find_relocated_prepared_split(make_config, relocation):
    config = make_config()
    config["training"]["epochs"] = 1
    flat = Path(config["dataset"]["path"])
    original = flat
    if relocation == "flattened":
        original = flat.parent / "variants" / flat.name
        original.parent.mkdir()
        flat.rename(original)
        config["dataset"]["path"] = str(original)

    result = run_training(config)
    config["checkpoint"] = result["last_checkpoint"]
    checkpoint = load_checkpoint(config["checkpoint"])
    moved = flat.with_name(f"{flat.name}_legacy") if relocation == "legacy" else flat
    original.rename(moved)
    if relocation == "legacy":
        replacement = prepare(config["dataset"], config["preparation"] | {"min_rating": None})
        assert replacement["fingerprint"] != checkpoint["dataset_fingerprint"]

    evaluated = evaluate_checkpoint(config)
    assert evaluated["dataset"]["fingerprint"] == checkpoint["dataset_fingerprint"]
    assert read_json(config["output"]["path"])["config"]["dataset"]["path"] == str(moved)
    assert config["dataset"]["path"] == str(original)
    config["training"]["epochs"] = 2
    resumed = run_training(config, "resume")
    saved = load_checkpoint(resumed["last_checkpoint"])
    assert saved["config"]["dataset"]["path"] == str(moved)
    assert saved["dataset_fingerprint"] == checkpoint["dataset_fingerprint"]


@pytest.mark.parametrize("strategy", ["global_temporal", "leave_one_out"])
def test_train_evaluate_finetune_and_refit(make_config, strategy, tmp_path):
    cfg = make_config()
    if strategy == "leave_one_out":
        cfg["dataset"]["path"] = str(tmp_path / "loo")
        prepare(cfg["dataset"], cfg["preparation"] | {"split_strategy": strategy})
    result = run_training(cfg)
    cfg["checkpoint"] = result["best_checkpoint"]
    evaluated = evaluate_checkpoint(cfg)
    assert read_json(cfg["output"]["path"])["seed"] == 42
    assert evaluated["metrics"]["recall@3"] is not None
    fine = deepcopy(cfg)
    fine.update(fit_split="train_val", target_split="val", run_name="fine")
    fine["training"].update(epochs=1, validate=False)
    fine["output"]["dir"] += "_fine"
    result_fine = run_training(fine, "finetune")
    checkpoint = load_checkpoint(result_fine["last_checkpoint"])
    assert checkpoint["epoch"] == 1 and checkpoint["stage"] == "finetune"
    assert checkpoint["parent_checkpoint"] == cfg["checkpoint"]
    refit = make_config(suffix="refit")
    refit["dataset"] = cfg["dataset"]
    refit["fit_split"] = "train_val"
    run_training(refit)
    refit["training"]["validate"] = True
    with pytest.raises(ValueError, match="Validation is in fit"):
        run_training(refit)


@pytest.mark.parametrize(
    "name",
    [
        "random",
        "mostpopular",
        "itemknn",
        "puresvd",
        "lightgcn",
        "ultragcn",
        "yambda50m_listens.sasrec",
    ],
)
def test_all_models_runner(make_config, name):
    cfg = make_config(name, suffix=name)
    cfg["training"]["epochs"] = 1
    summary = run_training(cfg)
    cfg["checkpoint"] = summary["best_checkpoint"]
    result = evaluate_checkpoint(cfg)
    assert result["support"]["n_queries"] > 0
    assert all(np.isfinite(value) for value in result["metrics"].values())


def test_baseline_evaluation_records_actual_cpu_device(make_config, monkeypatch):
    config = make_config("puresvd")
    config["checkpoint"] = run_training(config)["best_checkpoint"]
    checkpoint = load_checkpoint(config["checkpoint"])
    checkpoint["config"]["runtime"]["device"] = "mps"
    save_checkpoint(config["checkpoint"], checkpoint)
    config["runtime"]["device"] = "mps"
    monkeypatch.setattr(
        "src.training.checkpoint_evaluation.configure_device", lambda runtime: runtime["device"]
    )

    result = evaluate_checkpoint(config)

    assert result["config"]["runtime"]["device"] == "mps"
    assert result["training_runtime"]["device"] == "cpu"
    assert result["environment"]["device"] == "cpu"


def test_ci_and_duplicate_detection(make_config):
    interval = confidence_interval([1, 2, 3])
    assert interval["mean"] == 2
    assert interval["upper"] == pytest.approx(4.4841377)
    assert confidence_interval([1])["upper"] is None
    cfg = make_config("mostpopular")
    cfg["checkpoint"] = run_training(cfg)["best_checkpoint"]
    result = evaluate_checkpoint(cfg)
    repeated = deepcopy(result)
    repeated.pop("training_runtime")
    repeated["config"]["checkpoint"] = "relative/best.pt"
    repeated["config"]["output"]["path"] = "another_result.json"
    repeated["timing"]["evaluation_seconds"] += 1
    assert aggregate([result, repeated]) == aggregate([result])

    conflict = deepcopy(result)
    conflict["metrics"]["recall@3"] += 0.1
    with pytest.raises(ValueError, match="Duplicate seed"):
        aggregate([result, conflict])
    conflict = deepcopy(result)
    conflict["checkpoint"] += ".other"
    with pytest.raises(ValueError, match="Duplicate seed"):
        aggregate([result, conflict])
    other = deepcopy(result)
    other["seed"] = 43
    other["config"]["seed"] = 43
    groups = aggregate([result, other])
    assert len(groups) == 1 and groups[0]["metrics"]["recall@3"]["n"] == 2
    other["fit_fingerprint"] = "different"
    assert len(aggregate([result, other])) == 2

    extended = deepcopy(result)
    extended["metrics"]["mrr@3"] = 0.5
    for bucket in extended["buckets"]["groups"].values():
        bucket["metrics"]["mrr@3"] = 0.5
    groups = aggregate([extended, result])
    assert len({group["comparison_id"] for group in groups}) == 2
    assert ["mrr@3" in group["metrics"] for group in groups] == [True, False]


def test_report_refresh_includes_new_model_in_existing_chart(make_config, tmp_path):
    results = tmp_path / "results"
    output = tmp_path / "report"

    def evaluate(model):
        config = make_config(model, suffix=model)
        config["training"]["epochs"] = 1
        config["evaluation"]["ks"] = [3]
        config["output"]["path"] = str(results / f"{model}.json")
        config["checkpoint"] = run_training(config)["best_checkpoint"]
        record = evaluate_checkpoint(config)
        record["buckets"]["groups"]["tail"]["metrics"]["tail_only@3"] = 0.25
        write_json(config["output"]["path"], record, overwrite=True)

    evaluate("sasrec")
    assert report(results, output)["groups"] == 1
    (chart,) = output.glob("*_ndcg_at_3.svg")
    assert "sasrec/ce" in chart.read_text()
    assert "puresvd" not in chart.read_text()
    notes = output / "notes.txt"
    notes.write_text("experiment notes")

    evaluate("puresvd")
    summary = report(results, output)
    assert summary["groups"] == 2 and summary["setup_mismatches"] == 0
    assert {group["model"] for group in read_json(output / "aggregate.json")} == {
        "puresvd",
        "sasrec",
    }
    with (output / "metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["model"] for row in rows} == {"puresvd", "sasrec"}
    assert {row["seeds"] for row in rows} == {"42"}
    assert len({row["comparison"] for row in rows}) == 1
    for row in rows:
        record = read_json(results / f"{row['model']}.json")
        assert row["n"] == "1"
        assert float(row["mean"]) == record["metrics"][row["metric"]]

    markdown = (output / "metrics.md").read_text()
    assert "puresvd" in markdown and "sasrec" in markdown
    assert "next_item" in markdown and "42" in markdown
    assert "Popularity buckets" in chart.read_text()
    assert "puresvd/analytic" in chart.read_text() and "sasrec/ce" in chart.read_text()
    (bucket_only,) = output.glob("*_tail_only_at_3.svg")
    assert "NA" in bucket_only.read_text()
    assert notes.read_text() == "experiment notes"


def test_report_highlights_setup_mismatches_without_pooling_seeds(make_config, tmp_path):
    results = tmp_path / "results"
    output = tmp_path / "report"
    config = make_config(suffix="base")
    config["training"]["epochs"] = 1
    config["evaluation"]["ks"] = [3]
    config["output"]["path"] = str(results / "base.json")
    config["checkpoint"] = run_training(config)["best_checkpoint"]
    base = evaluate_checkpoint(config)
    assert base["sasrec_context"] == {
        "training_window_version": 2,
        "evaluation_context_length": 6,
    }

    replica = deepcopy(base)
    replica.update(seed=43, run_id="replica")

    tuned = deepcopy(base)
    tuned["run_id"] = "tuned"
    tuned["config"]["training"]["learning_rate"] = 0.0002

    legacy = deepcopy(base)
    legacy.update(seed=44, run_id="legacy")
    legacy.pop("sasrec_context")

    changed = deepcopy(base)
    changed.update(seed=45, run_id="changed")
    changed["config"]["training"]["batch_size"] = 128

    other_split = deepcopy(base)
    other_split["run_id"] = "other_split"
    other_split["dataset"]["fingerprint"] = "other-fingerprint"
    other_split["config"]["dataset"]["path"] = "data/alternate-split"

    for record in (replica, tuned, legacy, changed, other_split):
        write_json(results / f"{record['run_id']}.json", record)
    summary = report(results, output)

    assert summary["groups"] == 5
    assert summary["setup_mismatches"] == 4
    groups = read_json(output / "aggregate.json")
    by_run = {run["run_id"]: group for group in groups for run in group["runs"]}
    assert by_run["base"]["seeds"] == [42, 43]
    assert by_run["legacy"]["seeds"] == [44]
    assert by_run["tuned"]["comparison_id"] == by_run["base"]["comparison_id"]
    assert by_run["other_split"]["comparison_id"] != by_run["base"]["comparison_id"]
    markdown = (output / "metrics.md").read_text()
    assert "## Setup mismatches" in markdown
    for field in (
        "dataset.fingerprint",
        "training.batch_size",
        "sasrec_context.training_window_version",
        "sasrec_context.evaluation_context_length",
    ):
        assert f"`{field}`" in markdown
    assert "`training.learning_rate`" not in markdown
    assert '"unknown"' in markdown
    assert "data/alternate-split" in markdown
