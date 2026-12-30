"""Independent Optuna studies using the same training runner as normal experiments."""

import csv
import warnings
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic

import optuna
from omegaconf import OmegaConf
from optuna.artifacts import FileSystemArtifactStore, upload_artifact
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState

from src.artifacts import atomic_path, fingerprint, write_json
from src.data import PreparedDataset
from src.errors import InvalidHyperparameters
from src.models import resolve_model_class
from src.models.sasrec import SASREC_WINDOW_VERSION, SASRec
from src.training import run_training


@contextmanager
def _study_lock(output, parallel):
    """Serialize study setup, trial claims, and exports without locking training."""
    if not parallel:
        yield
        return

    from fcntl import LOCK_EX, flock

    with (output / ".study.lock").open("a") as stream:
        flock(stream, LOCK_EX)
        yield


def _write_trial_index(path, trials, records, parameters):
    metric_names = sorted({name for row in records for name in row.get("validation_metrics", {})})
    columns = [
        "number",
        "state",
        "value",
        "best_epoch",
        "failure",
        "config_path",
        "validation_artifact_id",
        *sorted(parameters),
        *(f"val_{name}" for name in metric_names),
    ]
    parent = path.parent.resolve()
    with (
        atomic_path(path, overwrite=True) as temporary,
        temporary.open("w", encoding="utf-8", newline="") as stream,
    ):
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for trial, record in zip(trials, records, strict=True):
            directory = trial.user_attrs.get("config", {}).get("output", {}).get("dir")
            config_path = None
            if directory:
                artifact = (Path(directory) / "config.yaml").resolve()
                if artifact.is_file():
                    config_path = (
                        artifact.relative_to(parent)
                        if artifact.is_relative_to(parent)
                        else artifact
                    )
            metrics = {
                f"val_{name}": val for name, val in record.get("validation_metrics", {}).items()
            }
            writer.writerow({**record, **record["params"], **metrics, "config_path": config_path})


def _search_specs(space, prefix=""):
    for name, spec in space.items():
        key = f"{prefix}.{name}" if prefix else name
        if not isinstance(spec, dict) or not spec:
            raise ValueError(f"Expected a search specification at tuning.space.{key}")
        if "type" in spec:
            yield key, spec
        else:
            yield from _search_specs(spec, key)


def _in_search_space(value, spec):
    kind = spec["type"]
    if kind == "categorical":
        return value in spec["choices"]
    if kind not in ("int", "float") or not isinstance(value, (int, float)):
        return False
    if not spec["low"] <= value <= spec["high"]:
        return False
    step = spec.get("step", 1 if kind == "int" else None)
    if step is None:
        return True
    if step <= 0:
        return False
    offset = (value - spec["low"]) / step
    return isclose(offset, round(offset), rel_tol=0, abs_tol=1e-8)


def _configure_tpe_start(study, search, starting_params, config, parallel, n_startup_trials):
    previous_trials = len(study.get_trials(deepcopy=False))
    if previous_trials:
        if not parallel:
            # Restarting with the original seed repeats TPE's startup samples.
            seed = (config["seed"] + previous_trials) % (2**32)
            study.sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_startup_trials)
        return
    if not config["tuning"].get("enqueue_default", True):
        return
    outside_space = [
        key for key, value in starting_params.items() if not _in_search_space(value, search[key])
    ]
    if outside_space:
        warnings.warn(
            "Skipping the starting trial. Config values outside the search space: "
            + ", ".join(outside_space),
            stacklevel=3,
        )
    else:
        study.enqueue_trial(starting_params, skip_if_exists=True)


def _run_trials(study, objective, output, parallel, limit, timeout, catch):
    deadline = None if timeout is None else monotonic() + timeout
    claimed_states = (TrialState.RUNNING, TrialState.COMPLETE, TrialState.FAIL, TrialState.PRUNED)
    while True:
        with ExitStack() as claim:
            claim.enter_context(_study_lock(output, parallel))
            if deadline is not None and monotonic() >= deadline:
                return
            if len(study.get_trials(deepcopy=False, states=claimed_states)) >= limit:
                return
            if isinstance(
                study.sampler, optuna.samplers.GridSampler
            ) and study.sampler.is_exhausted(study):
                return

            def run_claimed_trial(trial):
                # Optuna has recorded the running trial by the time it calls the objective.
                claim.close()
                return objective(trial)

            study.optimize(run_claimed_trial, n_trials=1, catch=catch)


def _export_study(study, output, config, identity, search, parallel):
    trials = study.get_trials(deepcopy=False)
    records = []
    for trial in trials:
        attrs = trial.user_attrs
        record = {
            "number": trial.number,
            "state": trial.state.name,
            "value": trial.value,
            "params": trial.params,
            "failure": attrs.get("failure"),
        }
        if trial.state == TrialState.COMPLETE and "validation_artifact_id" in attrs:
            record["best_epoch"] = attrs["best_epoch"]
            record["validation_artifact_id"] = attrs["validation_artifact_id"]
            record["validation_metrics"] = {
                name.removeprefix("val_"): value
                for name, value in attrs.items()
                if name.startswith("val_")
            }
        records.append(record)
    _write_trial_index(output / "trials.csv", trials, records, search)

    completed = [trial for trial in trials if trial.state == optuna.trial.TrialState.COMPLETE]
    best_config, best_value, best_params = None, None, {}
    if completed:
        # Select from the same snapshot used for the trial index.
        best_trial = max(completed, key=lambda trial: trial.value)
        best = deepcopy(best_trial.user_attrs["config"])
        best["run_name"] = config["run_name"] + "_tuned"
        best["output"]["dir"] = "outputs/" + best["run_name"]
        best["output"]["path"] = f"results/{best['dataset']['name']}/{best['run_name']}_test.json"
        best["checkpoint"] = None
        path = output / "best.yaml"
        with atomic_path(path, overwrite=True) as temporary:
            OmegaConf.save(OmegaConf.create(best), temporary)
        best_config = str(path.resolve())
        best_value, best_params = best_trial.value, best_trial.params
    summary = {
        "study": study.study_name,
        "identity": identity,
        "trial_limit": study.user_attrs["trial_limit"],
        "best_value": best_value,
        "best_params": best_params,
        "best_config": best_config,
        "trials": records,
    }
    write_json(output / "study.json", summary, overwrite=True)
    if not completed and (not parallel or all(trial.state.is_finished() for trial in trials)):
        raise ValueError("Study has no completed trials")
    return summary


def tune(config, *, output_dir=None):
    if (
        config["fit_split"] != "train"
        or config["target_split"] != "all"
        or config["training"]["validate"] is False
    ):
        raise ValueError("Tuning requires train-only fit and independent validation")
    options = config.get("tuning", {})
    parallel = options.get("parallel_mode", True)
    n_startup_trials = options.get("n_startup_trials", 10)
    space = options.get("space")
    if not space:
        raise ValueError(
            "Empty tuning.space; select a search preset such as -cn ml1m.tuning.sasrec"
        )
    if not isinstance(space, dict):
        raise ValueError("tuning.space must be a mapping")
    trial_limit = options["trials"]
    if type(trial_limit) is not int or trial_limit < 1:
        raise ValueError("tuning.trials must be a positive integer")
    loss = config["model"]["loss"] or {}
    sce_space = options.get("sce_space")
    if sce_space and loss.get("name") == "sce":
        space = OmegaConf.to_container(OmegaConf.merge(sce_space, space))
    search = {}
    starting_params = {}
    field_values = {}
    missing = object()
    fixed_fields = {"model.name", "model._target_", "model.loss.name", "training.validate"}
    for key, spec in _search_specs(space):
        linked = spec.get("also_set")
        fields = (key,) if linked is None else (key, linked)
        for field in fields:
            if (
                not isinstance(field, str)
                or not field.startswith(("model.", "training."))
                or field in fixed_fields
            ):
                raise ValueError(f"Tuning cannot vary this field: {field}")
            if field in field_values:
                raise ValueError(f"Duplicate tuning parameter: {field}")
            value = config
            for part in field.split("."):
                value = value.get(part, missing) if isinstance(value, dict) else missing
            if value is missing or isinstance(value, (dict, list)):
                raise ValueError(f"Tuning parameter must be an existing scalar field: {field}")
            if field.startswith("training.") and config["model"]["loss"] is None:
                raise ValueError(f"Analytic models do not use training hyperparameters: {field}")
            field_values[field] = value
        search[key] = spec
        starting_params[key] = field_values[key]
        # A preset with unequal field values cannot be represented by the sampled parameter.
        if linked is not None and field_values[key] != field_values[linked]:
            starting_params[key] = missing
    if options["sampler"] == "grid":
        if any(spec["type"] != "categorical" for spec in search.values()):
            raise ValueError("Grid spaces require categorical choices for every parameter")
        sampler = optuna.samplers.GridSampler(
            {key: spec["choices"] for key, spec in search.items()}, seed=config["seed"]
        )
    elif options["sampler"] == "tpe":
        sampler = optuna.samplers.TPESampler(
            seed=None if parallel else config["seed"],
            constant_liar=parallel,
            n_startup_trials=n_startup_trials,
        )
    else:
        raise ValueError("sampler must be grid or tpe")
    model_class = resolve_model_class(config["model"])
    dataset = PreparedDataset(config["dataset"]["path"])
    history = dataset.history(config["fit_split"], config["max_seq_length"], config["min_history"])
    # Check and cache validation data before any trial can run or fail.
    dataset.split("val")
    identity = fingerprint(
        {
            "dataset": dataset.metadata["fingerprint"],
            "model": config["model"],
            "history": [config["max_seq_length"], config["min_history"]],
            "protocol": config["evaluation"],
            "training": config["training"],
            "runtime": config["runtime"],
            "space": search,
            "seed": config["seed"],
            "sampler": options["sampler"],
            # Preserve the identity of existing grid studies using the old defaults.
            "pruning": [False, 0],
        }
        | (
            {"sasrec_window_version": SASREC_WINDOW_VERSION}
            if issubclass(model_class, SASRec)
            else {}
        )
    )
    name = (
        options["study_name"]
        or f"{config['model']['name']}_{config['dataset']['name']}_{identity[:16]}"
    )
    output_root = Path(config["output"]["dir"] if output_dir is None else output_dir)
    default_output = output_dir is None and output_root == Path("outputs") / config["run_name"]
    storage = options["storage"]
    if parallel:
        output = (Path("optuna_outputs") if default_output else output_root) / name
        output.mkdir(parents=True, exist_ok=True)
        storage = JournalStorage(JournalFileBackend(str(output / "study.journal")))
    else:
        if default_output:
            output_root = Path("optuna_outputs") / config["run_name"]
        output = output_root / "tuning" / name
        if storage and storage.startswith("sqlite:///"):
            Path(storage.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    with _study_lock(output, parallel):
        study = optuna.create_study(
            study_name=name,
            storage=storage,
            direction="maximize",
            sampler=sampler,
            pruner=optuna.pruners.NopPruner(),
            load_if_exists=True,
        )
        stored_identity = study.user_attrs.get("identity")
        if stored_identity is None:
            study.set_user_attr("identity", identity)
        elif stored_identity != identity:
            raise ValueError("Existing study belongs to another experiment/protocol")
        stored_limit = study.user_attrs.get("trial_limit")
        if stored_limit is None:
            study.set_user_attr("trial_limit", trial_limit)
        elif stored_limit != trial_limit:
            raise ValueError(
                f"Existing study has a trial limit of {stored_limit}. Set tuning.trials={stored_limit}."
            )
        if isinstance(sampler, optuna.samplers.TPESampler):
            _configure_tpe_start(study, search, starting_params, config, parallel, n_startup_trials)
    if storage is None:
        # Each in-memory study starts again at trial 0, so reserve its own directory.
        try:
            output.mkdir(parents=True)
        except FileExistsError:
            output = Path(mkdtemp(prefix=f"{output.name}_", dir=output.parent))
    else:
        output.mkdir(parents=True, exist_ok=True)

    artifact_dir = output / "artifacts"
    if isinstance(storage, str) and storage.startswith("sqlite:///"):
        artifact_dir = Path(storage.removeprefix("sqlite:///")).parent / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_store = FileSystemArtifactStore(artifact_dir)
    trial_errors = (InvalidHyperparameters, RuntimeError, FloatingPointError)

    def objective(trial):
        cfg = OmegaConf.create(config)
        for key, spec in search.items():
            kind = spec["type"]
            if kind == "categorical":
                value = trial.suggest_categorical(key, spec["choices"])
            elif kind in ("int", "float"):
                method = trial.suggest_int if kind == "int" else trial.suggest_float
                kwargs = {k: v for k, v in spec.items() if k not in {"type", "also_set"}}
                value = method(key, **kwargs)
            else:
                raise ValueError(f"Unknown search type {kind}")
            OmegaConf.update(cfg, key, value, merge=False)
            if linked := spec.get("also_set"):
                OmegaConf.update(cfg, linked, value, merge=False)
        cfg.output.dir = str(output / f"trial_{trial.number}")
        cfg.output.overwrite = False
        cfg.run_name = f"{config['run_name']}_trial{trial.number}"
        trial_config = OmegaConf.to_container(cfg, resolve=True)
        trial.set_user_attr("config", trial_config)

        try:
            summary = run_training(
                trial_config,
                epoch_callback=lambda epoch, metric: trial.report(metric, step=epoch),
                prepared_data=(dataset, history),
                save_checkpoints=False,
                full_validation_at_end=True,
            )
        except trial_errors as error:
            trial.set_user_attr("failure", str(error))
            raise
        validation = summary["validation"]
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / f"trial_{trial.number}_validation.json"
            write_json(path, {"best_epoch": summary["best_epoch"], **validation})
            artifact_id = upload_artifact(
                artifact_store=artifact_store, file_path=str(path), study_or_trial=trial
            )
        trial.set_user_attr("best_epoch", summary["best_epoch"])
        for name, value in validation["metrics"].items():
            trial.set_user_attr(f"val_{name}", value)
        for name, group in validation["buckets"]["groups"].items():
            trial.set_user_attr(f"validation_bucket_{name}", group["metrics"])
        trial.set_user_attr("validation_artifact_id", artifact_id)
        return summary["best_value"]

    _run_trials(study, objective, output, parallel, trial_limit, options["timeout"], trial_errors)
    with _study_lock(output, parallel):
        return _export_study(study, output, config, identity, search, parallel)
