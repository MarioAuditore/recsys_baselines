# Recommender System Baselines

Run next-item recommendation experiments with a shared data split, training history, and evaluation protocol. The CLI covers dataset preparation, model training, Optuna tuning, and reports across runs and seeds.

[Install](#install) · [Quickstart](#quickstart) · [Prepare data](#prepare-data) · [Train](#train) · [Evaluate and report](#evaluate-and-report) · [Tune with Optuna](#tune-with-optuna) · [Resume, fine-tune, or refit](#resume-fine-tune-or-refit) · [Development](#development)

## Install

Use **Python 3.11 or newer** and run the examples from the repository root. Install with `uv` to use the committed lockfile.

```bash
uv sync --locked
source .venv/bin/activate
```

For pip, create and activate a virtual environment first.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

For the development tools, use `uv sync --locked --extra dev` or `python -m pip install -e '.[dev]'`.

## Quickstart

Run the whole pipeline on a deterministic sample of 512 MovieLens 1M users. The CPU smoke preset runs two short epochs. This example uses separate paths for the sample, checkpoints, and report.

### 1. Download and prepare

```bash
python -m src.download -cn ml1m.dataset
python -m src.prepare -cn ml1m.dataset \
  preparation.sample_users=512 \
  dataset.path=data/global_temporal_split/ml1m_quickstart
```

If the MovieLens ZIP is already on disk, skip the download and pass `dataset.input_path=/absolute/path/to/ml-1m.zip` to `prepare`. The default archive location is `data/raw/ml1m/ml-1m.zip`.

### 2. Train SASRec

```bash
python -m src.train -cn ml1m.sasrec runtime=cpu_smoke \
  dataset.path=data/global_temporal_split/ml1m_quickstart \
  run_name=ml1m_sasrec_quickstart_seed42
```

The best checkpoint is `outputs/ml1m_sasrec_quickstart_seed42/best.pt`.

### 3. Evaluate and open the report

```bash
python -m src.evaluate \
  checkpoint=outputs/ml1m_sasrec_quickstart_seed42/best.pt \
  split=val output.path=results/ml1m_quickstart/sasrec_val_seed42.json

python -m src.evaluate \
  checkpoint=outputs/ml1m_sasrec_quickstart_seed42/best.pt \
  split=test output.path=results/ml1m_quickstart/sasrec_test_seed42.json

python -m src.report \
  reporting.input_dir=results/ml1m_quickstart \
  reporting.output_dir=reports/ml1m_quickstart
```

Open `reports/ml1m_quickstart/metrics.md`. For a full run, [prepare the full dataset](#prepare-data) and [choose a regular runtime](#choose-a-runtime).

## Prepare data

### Download and prepare a preset

Run `src.download` first to get the raw file, then run `src.prepare` with the same `-cn <dataset>.dataset` preset. If the raw file is already on disk, start with `src.prepare` and pass `dataset.input_path=/absolute/path/to/file` if needed. The MovieLens preset prepares the full dataset by default.

```bash
python -m src.download -cn ml1m.dataset
python -m src.prepare -cn ml1m.dataset
```

| Dataset prefix | Source |
| --- | --- |
| `ml1m` | MovieLens 1M |
| `amazon_beauty` | Amazon Reviews 2023 Beauty and Personal Care, 5-core |
| `amazon_clothing` | Amazon Reviews 2023 Clothing, Shoes and Jewelry, 5-core |
| `amazon_sports` | Amazon Reviews 2023 Sports and Outdoors, 5-core |
| `yambda50m_listens` | Yambda 50M listens |
| `yambda50m_likes` | Yambda 50M likes |

The downloader records the raw file's checksum. Preparation writes `train.csv`, `val.csv`, `test.csv`, ID mappings, and `metadata.json` under `dataset.path`. Reuse an existing prepared split by passing its path to training. Give a new preparation recipe its own `dataset.path`.

The Amazon presets download the publisher's unsplit 5-core ratings to `data/raw/<dataset>/5core/`. Preparation keeps every rating in that source by default. The publisher applies 5-core filtering to the source as a whole, so the resulting training split can contain users or items with fewer than five events. [Amazon Reviews 2023 5-core files](https://amazon-reviews-2023.github.io/data_processing/5core.html#before-data-splitting)

### Choose whether to filter ratings or listens

Default presets keep all rating values and all play durations from their raw sources. Use a `_filter` preset to apply an engagement cutoff before splitting.

| Filtered preset prefix | Events kept |
| --- | --- |
| `ml1m_filter` | Ratings of 4 and above |
| `amazon_beauty_filter`, `amazon_clothing_filter`, `amazon_sports_filter` | Ratings of 4 and above within the source's 5-core data |
| `yambda_50m_listens_filter` | Listens with strictly more than 50% played |

Each filtered dataset has its own folder under `configs/datasets/` with training presets and Optuna search spaces. Its download command uses the same raw file as the corresponding unfiltered dataset. If you already have that file, run preparation directly.

```bash
python -m src.prepare -cn ml1m.dataset
python -m src.prepare -cn ml1m_filter.dataset

python -m src.train -cn ml1m_filter.sasrec
python -m src.tune -cn ml1m_filter.tuning.sasrec
```

The presets prepare splits under `data/global_temporal_split/<dataset-name>/`. For example, MovieLens uses `ml1m/` and `ml1m_filter/` side by side. If `ml1m/` still contains the original filtered split, move it to `ml1m_legacy/` before preparing the unfiltered version. Checkpoint commands look up the relocated split by its saved fingerprint. On this layout, checkpoints saved with paths under the former `variants/` subdirectory also resolve to the matching split. If a previous run already uses the default checkpoint directory, set a new `run_name` when training on the new split.

Select custom cutoffs with `preparation.min_rating=5` or `preparation.listen_threshold=75`. Set `preparation.listen_operator=ge` to include events exactly at the duration cutoff. Use `dataset.path` to give a custom recipe its own split directory, and use that path when training or tuning on it. The full preparation options are in [the base config](configs/base.yaml).

### Download another Amazon category

Reuse an Amazon preset. Set the exact, case-sensitive category and a distinct local dataset name. Keep the same overrides for training or tuning.

```bash
python -m src.download -cn amazon_beauty.dataset \
  dataset.category=Books dataset.name=amazon_books
python -m src.prepare -cn amazon_beauty.dataset \
  dataset.category=Books dataset.name=amazon_books
```

The example prepares `data/global_temporal_split/amazon_books/`. See the [publisher's 5-core category names](https://amazon-reviews-2023.github.io/data_processing/5core.html#statistics).

### Change the preparation budget or sample users

The default RAM budget for DuckDB's buffer manager is **2 GB**. DuckDB can spill temporary data to disk, and total process memory can exceed the buffer budget. Use `preparation.memory_limit` to adjust it. [DuckDB memory limit](https://duckdb.org/docs/stable/configuration/pragmas#memory-limit)

```bash
python -m src.download -cn amazon_beauty.dataset
python -m src.prepare -cn amazon_beauty.dataset preparation.memory_limit=8GB
```

Use `preparation.sample_users=512` for a deterministic sample in a smoke run. Preparation uses all eligible users by default.

### Choose the split

| Strategy | Behavior |
| --- | --- |
| `global_temporal` (default) | Split by two shared timestamp cutoffs, using 80/10/10 event quantiles after filtering. Equal timestamps stay together. |
| `leave_one_out` | For each user, hold out the last event for test and the second-last for validation. Earlier events go to training. Users need at least three eligible events, and ties follow source order. |

Both strategies build user and item mappings from training. Held-out events with unknown users or items are excluded and counted in `metadata.json`. Prepared timestamps are in milliseconds, IDs are zero-based, and repeated events are preserved.

Use global temporal splitting (GTS) for a benchmark with a shared chronology. Leave-one-out preserves each user's order, so one user's training events can occur after another user's held-out target. Report the two protocols separately. [Gusak et al., *Time to Split*, RecSys 2025](https://arxiv.org/abs/2507.16289)

The split examples below use the MovieLens archive from the [download step](#download-and-prepare-a-preset). A separate `dataset.path` lets you keep a **different global split ratio** alongside the default.

```bash
python -m src.prepare -cn ml1m.dataset \
  'preparation.ratios=[0.7,0.15,0.15]' \
  dataset.path=data/global_temporal_split/ml1m_70_15_15
```

To use fixed cutoffs, pass two millisecond timestamps, such as `'preparation.boundaries=[975700915000,977938855000]'`. The cutoffs take precedence over the ratios.

### Leave-one-out

```bash
python -m src.prepare -cn ml1m.dataset \
  preparation.split_strategy=leave_one_out \
  dataset.path=data/leave_one_out/ml1m_unfiltered

python -m src.train -cn ml1m.sasrec \
  dataset.path=data/leave_one_out/ml1m_unfiltered \
  run_name=sasrec_ml1m_loo_seed42
```

Evaluate `outputs/sasrec_ml1m_loo_seed42/best.pt` as usual. Both holdouts use training history by default. To include validation events in test history, [fine-tune or refit](#resume-fine-tune-or-refit) after choosing the hyperparameters.

### Prepare your own CSV

Start with `src.prepare` when you have a local CSV. The [generic preset](configs/datasets/dataset.yaml) expects `timestamp,item_id,user_id` and an optional `rating` column. Set `dataset.timestamp_scale=1000` for seconds or `1` for milliseconds.

```bash
python -m src.prepare -cn datasets.dataset dataset.name=my_dataset \
  dataset.input_path=/absolute/path/to/events.csv \
  dataset.timestamp_scale=1000

python -m src.train -cn datasets.dataset dataset.name=my_dataset model=sasrec
```

## Train

```bash
python -m src.train -cn ml1m.sasrec
```

This command uses the full prepared MovieLens 1M split. Use `-cn <dataset>.<model>` to change presets. Add `dataset.path=...` if you prepared a separate split. With no `-cn`, Hydra uses the [default config](configs/config.yaml).

| Preset suffix | Model |
| --- | --- |
| `sasrec` | SASRec with Scalable Cross-Entropy (SCE) on Yambda, Amazon Beauty, and Amazon Clothing. Amazon Sports and MovieLens 1M use full-catalog cross-entropy (CE). Filtered presets use the same loss as their base dataset. |
| `lightgcn` | LightGCN with Bayesian Personalized Ranking (BPR) |
| `ultragcn` | UltraGCN with user–item and item–item constraints |
| `random`, `mostpopular` | Random scores or popularity by interaction count |
| `itemknn`, `puresvd` | Item–item nearest neighbors or truncated SVD |

### Choose a runtime

| Runtime | Use |
| --- | --- |
| `cpu` | Default for training and evaluation |
| `cpu_smoke` | Two epochs, up to three batches per epoch, batch size 8, and a 16-event history limit |
| `cuda` | NVIDIA GPU with a compatible PyTorch build and driver. Use `training.amp=true` for mixed precision. |
| `mps` | Apple Silicon GPU. LightGCN requires sparse matrix multiplication and backward support. |

SASRec CE/SCE, LightGCN, and UltraGCN were smoke-tested on an M1 Pro with PyTorch 2.15. Random, MostPopular, ItemKNN, and PureSVD fit and score on CPU. Evaluation JSON records the effective device. Report generation runs on CPU.

### Set or inspect hyperparameters

Edit the chosen hyperparameters in a [fixed training preset](configs/datasets/ml1m/sasrec.yaml) to save values for future runs. Each neural preset declares its loss and loss parameters under `model.loss` and inherits shared model settings. Neural models share a training batch size of 512 from [`general.yaml`](configs/general.yaml). To change one run, pass `key=value` overrides.

Set `max_seq_length` in the dataset's [`dataset.yaml`](configs/datasets/ml1m/dataset.yaml) to change the history length for all its models. Training and tuning presets inherit this value. Pass an override such as `max_seq_length=50` for one run.

```bash
python -m src.train -cn ml1m.sasrec runtime=cuda \
  training.batch_size=1024 run_name=sasrec_ml1m_cuda_bs1024_seed42
```

Full CE scores the whole active catalog at each supervised position, so memory use depends on the batch size, history length, and catalog size. Use `--cfg job --resolve` to print the resolved configuration. Add `--package training` to show only the training settings.

```bash
python -m src.train -cn ml1m.sasrec runtime=cuda \
  training.batch_size=1024 --cfg job --resolve --package training
```

### Find the checkpoints

All models use the same effective history, built from each user's most recent `max_seq_length` fit events. Users need at least `min_history` events. That history defines the active item catalog.

The [general config](configs/general.yaml) sets a **1,000-epoch budget** and **100 epochs of patience**. By default, neural runs fit on training data, validate each epoch, and select the best checkpoint by **NDCG@10**. Early stopping counts epochs without improvement on that metric. Use a regular runtime and `training.max_batches=null` for full epochs. Analytic baselines fit once. [Evaluation defaults](configs/evaluation/default.yaml)

| File in `outputs/<run_name>/` | Contents |
| --- | --- |
| `best.pt` | Best validation checkpoint, or latest checkpoint when validation is off |
| `last.pt` | Latest checkpoint with state for resuming neural training |
| `config.yaml` | Resolved run settings. `src.train` also prints this YAML at the end of the run. |
| `validation.jsonl` | Per-epoch loss, optimizer steps, metrics, and query counts |
| `summary.json` | Selected epoch, validation score, and checkpoint paths |

The default run name includes model, dataset, and seed. Use a distinct `run_name` or `output.dir` to start a new run with changed settings. Set `output.overwrite=true` only when you intend to replace existing checkpoints. Load checkpoints from sources you trust.

### Use a model from another Python module

Put your model class in an importable module and set `model._target_` to its dotted class path. Install the module in the environment used for training, evaluation, and tuning. The class path is saved as a string in checkpoints and Optuna exports. Use the same version of your module when restoring a checkpoint.

Save the following preset as `experiments/experimental.yaml`.

```yaml
defaults:
  - /datasets/ml1m/dataset
  - /execution
  - /optuna: tpe
  - _self_
model:
  name: experimental
  _target_: research_models.ExperimentalModel
  embedding_dim: 64
  loss:
    name: ce
tuning:
  space:
    model:
      embedding_dim:
        type: categorical
        choices: [32, 64, 128]
```

```bash
python -m src.train --config-dir "$PWD/experiments" -cn experimental runtime=cpu_smoke
python -m src.tune --config-dir "$PWD/experiments" -cn experimental runtime=cpu_smoke tuning.trials=3
```

A trainable model extends `torch.nn.Module` and accepts `(history, config)`. Its `training_batches(history, batch_size, target_start=None, *, target_mask=None)` yields arguments for `loss(*batch)`, which returns a scalar tensor. For evaluation, implement `prepare_scoring(history)`, `encode(users, history)`, and `score(encoded, items)`. The last method returns finite scores shaped `[users, items]`. Set `model.loss.name` to identify your objective in the results.

Use the regular `evaluate` and `resume` commands with the saved checkpoint. For an analytic model, subclass `Baseline`, accept `(history, config, seed)`, and set `model.loss: null`.

## Evaluate and report

### Score validation and test

```bash
python -m src.evaluate checkpoint=outputs/sasrec_ml1m_seed42/best.pt split=val
python -m src.evaluate checkpoint=outputs/sasrec_ml1m_seed42/best.pt split=test
```

Evaluation reloads the checkpoint's model, dataset, history, and runtime settings. The default split is `test`. Each result goes to `results/<dataset>/<run_name>_<split>.json`. Use `output.path` to keep a separate result when comparing protocols or runtimes.

### Evaluate on a GPU

```bash
python -m src.evaluate checkpoint=outputs/sasrec_ml1m_seed42/best.pt \
  runtime=cuda split=test \
  output.path=results/ml1m_gpu/sasrec_test_seed42.json
```

CUDA neural models score and rank candidate blocks on the GPU, then send the top item IDs to the CPU for metrics. Use `runtime=mps` on Apple Silicon to score on the GPU with CPU ranking.

The [evaluation defaults](configs/evaluation/default.yaml) are `evaluation.user_batch_size=512` and `evaluation.item_block_size=4096`. The user batch sets how many histories are encoded at once. The item block bounds the number of candidate scores held at a time. Both are independent of the training batch size. Evaluation uses the checkpoint's saved settings unless you pass overrides.

### Interpret the metrics

The default `next_item` protocol uses the first eligible held-out event per user and ranks the entire active catalog, including items the user has seen. An eligible target comes from a user and item in the effective fit history. Evaluation builds the input from the checkpoint's fit split and keeps it fixed throughout the held-out period. Set `evaluation.protocol=next_new_item` to select the first eligible unseen target and mask all previously seen items. Check query counts and exclusions in the JSON before comparing runs.

Set K values with an override such as `'evaluation.ks=[10,20,50]'`. During training or tuning, include the cutoff in `evaluation.selection_metric`.

| Metric | What it measures |
| --- | --- |
| Recall@K | Fraction of queries with the target in the top K, equivalent to hit rate for a single target |
| NDCG@K | Rank-discounted gain, with higher scores for targets ranked nearer the top |
| Coverage@K | Fraction of the active catalog recommended at least once |
| ARP@K | Average training interaction count of the recommended items |

Popularity buckets divide items into head, mid, and tail groups with roughly equal training interaction mass. Bucket Recall and NDCG group queries by target popularity. Coverage, ARP, and exposure describe the recommended items. Undefined metrics appear as `null`.

### Build a report

```bash
python -m src.report reporting.input_dir=results/ml1m \
  reporting.output_dir=reports/ml1m
```

The report reads evaluation JSON files under `reporting.input_dir`. Open `reports/ml1m/metrics.md` for tables. The same folder contains `metrics.csv`, `aggregate.json`, and PNG and SVG plots.

Different model hyperparameters get separate rows. The report pools seeds within a matching configuration and adds a 95% Student's t confidence interval when at least two seeds contribute. Change it with `reporting.confidence`. Within each dataset and evaluation split, the **Setup mismatches** section lists any differing benchmark or fixed training settings and the groups that used each value. The Runs table identifies their dataset folders. Distinct test and validation splits use separate panels.

Use full epochs and multiple seeds for model quality comparisons. With `max_seq_length=100`, SASRec takes up to 101 training events per user to produce 100 input positions and their next-item targets. Evaluation uses up to 100 recent events, capped at the longest available training context. Both stages pad to the longest input in each batch.

Start a new training run or Optuna study to use the extra target event with SASRec. Reports group SASRec seeds by the recorded training window version and effective evaluation context. Older result files without this metadata show an unknown context when compared with newer runs.

## Tune with Optuna

### Start a TPE search

Use `-cn <dataset>.tuning.<model>` to search the model's full configured space. Each epoch computes only `evaluation.selection_metric` (default `ndcg@10`) using exact rankings at its cutoff. The dashboard and the compact `validation.jsonl` log record that score. Training stops at `training.epochs` or after `training.patience` consecutive epochs without improvement.

At the end of each trial, the runner evaluates the best epoch once on the validation split at all configured cutoffs. For neural models, it keeps the best weights in CPU memory until this pass. The best selection score still drives Optuna. The study saves one downloadable JSON artifact per completed trial with the full validation metrics and popularity breakdowns. `trials.csv` and `study.json` include the best epoch, overall metrics, and artifact ID. For the final test report, train the winning config and run `src.evaluate` on its checkpoint.

Tuning presets are available for `sasrec`, `lightgcn`, `ultragcn`, `itemknn`, and `puresvd`.

```bash
python -m src.tune -cn ml1m.tuning.sasrec runtime=cpu \
  training.epochs=30 tuning.trials=20 \
  tuning.study_name=ml1m_sasrec_tpe
```

TPE starts sampling adaptively after 100 completed trials in the study. Set `tuning.n_startup_trials` to change this threshold. On a fresh study, the 20-trial example stays in the startup phase. The default budget is **1,000 total trial attempts per study**. A trial uses a slot as soon as a worker claims it, including trials that later fail or are interrupted. A fresh study enqueues the resolved training preset as trial 0 when its tuned values fit the search space. The CLI warns and samples from the configured space when a preset value falls outside it. Use `tuning.enqueue_default=false` to disable the starting trial. [TPE defaults](configs/optuna/tpe.yaml)

If you started a study with Optuna pruning enabled, choose a new study name for the current training protocol.

### Change the search space

Search presets under each dataset's [`tuning/`](configs/datasets/ml1m/tuning/) folder combine the fixed training preset with a [shared search space](configs/optuna/). Dataset-specific search ranges are set in the corresponding tuning preset. SASRec uses the [CREATE search space](configs/optuna/sasrec_space.yaml) for embedding size, layers, attention heads, feed-forward width, dropout, and learning rate. Set `training.batch_size` to use a different fixed value throughout a study. When resuming an existing study, use the batch size it started with.

```bash
python -m src.tune -cn ml1m.tuning.sasrec runtime=cuda \
  training.batch_size=1024 \
  tuning.study_name=ml1m_sasrec_cuda
```

Override a field in `tuning.space` when you want to change what Optuna samples. Choose a new study name for a changed search space or fixed batch size.

### Tune SASRec and SCE together

When the resolved loss is SCE, each `tuning.sasrec` trial chooses the architecture, learning rate, and SCE settings together and scores the combination on validation data.

```bash
python -m src.tune -cn amazon_beauty.tuning.sasrec runtime=cuda \
  tuning.study_name=amazon_beauty_sasrec_balanced
```

The search tries balanced `(n_buckets, bucket_size_x)` pairs of `(117, 117)` and `(202, 202)`. The first pair applies the paper's balanced sizing rule to roughly 3,400 supervised positions per batch, estimated for Beauty and Clothing at batch size 512. The second matches the training preset. Optuna records the shared value as `model.loss.n_buckets`, and the saved configs record both fields. The search also varies `bucket_size_y` over 64, 256, and 512 and `mix_x` over false and true. Use `tuning.sce_space.model.loss` to override the choices. [SCE search space](configs/optuna/sce_space.yaml) · [Mezentsev et al., *Scalable Cross-Entropy Loss*, RecSys 2024, §4.2](https://arxiv.org/pdf/2409.18721#page=6)

### Run trials in parallel

Parallel mode is on by default and uses a persistent journal on Linux and macOS. Start with one worker and add more by launching the same search in separate terminals or Slurm tasks. Use the same preset, dataset, study name, output directory, and `tuning.trials` on every worker. For tasks on different nodes, put the study directory on a shared filesystem with cross-node file locking. With two local CUDA GPUs, give each worker a GPU using `CUDA_VISIBLE_DEVICES`.

```bash
CUDA_VISIBLE_DEVICES=0 python -m src.tune -cn ml1m.tuning.sasrec runtime=cuda \
  tuning.trials=10 \
  tuning.study_name=ml1m_sasrec_parallel

CUDA_VISIBLE_DEVICES=1 python -m src.tune -cn ml1m.tuning.sasrec runtime=cuda \
  tuning.trials=10 \
  tuning.study_name=ml1m_sasrec_parallel
```

These two commands share a budget of **10 trials total**, with one trial at a time per worker. The starting preset is queued once per study. The `seed` in the run name controls training randomness, including initialization and batch order. Parallel TPE workers use independent sampler randomness and account for trials that are still running. [Optuna parallel optimization](https://optuna.readthedocs.io/en/v4.9.0/tutorial/10_key_features/004_distributed.html#multi-process-optimization)

Journal-backed studies keep `study.journal`, the `best.yaml`, `study.json`, and `trials.csv` exports, and each trial's config and validation log together under `optuna_outputs/<study_name>/`. The study's `artifacts/` folder holds the validation JSON files. Optuna stores each file under its artifact ID and shows its original name in the Dashboard. Trial training skips model and optimizer checkpoints. Workers refresh the exports as they finish. Pass `output.dir` to choose another parent folder for the study. Use a distinct study name for each experiment in that folder, or omit `tuning.study_name` to let the project generate a name.

### Watch live trials in Optuna Dashboard

Install Optuna Dashboard in your environment, then open the journal from the study directory. For an HPC run, you can also point the Dashboard at local copies of the journal and `artifacts/` folder and refresh them while the workers run.

```bash
python -m pip install optuna-dashboard
cd optuna_outputs/ml1m_sasrec_parallel
optuna-dashboard ./study.journal --artifact-dir ./artifacts --host 127.0.0.1 --port 8080
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080). [Optuna Dashboard installation and journal support](https://optuna-dashboard.readthedocs.io/en/stable/getting-started.html#command-line-interface)

In the study's Trial List, select a completed trial. **User Attributes** shows `best_epoch`, scores such as `val_ndcg@10`, and the `validation_bucket_*` breakdowns. **Artifacts** offers the full `trial_<number>_validation.json` for download. These fields and artifacts are available for trials run with this version. [Optuna Dashboard artifact setup](https://optuna-dashboard.readthedocs.io/en/latest/configuration.html#artifact-storage)

### Resume a study and use the winner

Repeat the worker command with the same study name, output directory, experiment settings, and trial limit. The limit is stored in the study and workers can claim the remaining slots. A study created before the shared limit was introduced adopts the limit from the first resumed run and counts its existing attempts. If the study has already reached or exceeded the limit, the command refreshes the exports with the existing trials. For a journal in the previous layout, set `output.dir` to the parent of the study folder, for example `output.dir=optuna_outputs/<run_name>/tuning/parallel`.

You can remove old `best.pt` and `last.pt` files from the study's trial directories once the old workers have stopped. Keep the study journal or SQLite database so Optuna can resume and recover the winning config.

A worker that receives `SIGTERM` during a trial records that trial as failed before exiting. Restart the worker to continue from the same journal.

For an existing SQLite study, pass `tuning.parallel_mode=false` and use the original `tuning.storage` path. The current serial default is `sqlite:///optuna_outputs/optuna.db`, with artifacts in `optuna_outputs/artifacts/` beside the database. To start an in-memory study, pass `tuning.parallel_mode=false tuning.storage=null`.

Serial studies store trial artifacts under `optuna_outputs/<run_name>/tuning/<study_name>/` by default. You can copy the winning `model` and `training` values into your fixed preset. The example below loads `best.yaml` from the default journal-based search.

```bash
python -m src.train \
  --config-path "$PWD/optuna_outputs/ml1m_sasrec_tpe" \
  --config-name best seed=43 run_name=sasrec_ml1m_tuned_seed43 \
  output.dir=outputs/sasrec_ml1m_tuned_seed43

python -m src.evaluate \
  checkpoint=outputs/sasrec_ml1m_tuned_seed43/best.pt split=test
```

The exported YAML is already resolved. Override fields such as `runtime.device=cuda` directly when using it.

## Resume, fine-tune, or refit

| Goal | Command | Starting point |
| --- | --- | --- |
| Continue training | `src.resume` | `last.pt`, including optimizer state |
| Adapt trained weights | `src.finetune` | A checkpoint's model weights with a new optimizer |
| Fit again on more data | `src.train` | Fresh weights with `fit_split=train_val` |

### Resume an interrupted run

```bash
python -m src.resume checkpoint=outputs/sasrec_ml1m_seed42/last.pt \
  training.epochs=150
```

`training.epochs` is the **new total epoch budget**. Resume uses the original run directory, data, training settings, and runtime.

### Fine-tune on validation events

```bash
python -m src.finetune checkpoint=outputs/sasrec_ml1m_seed42/best.pt \
  run_name=sasrec_ml1m_finetune_seed42 \
  training.learning_rate=0.0001 training.epochs=10
```

Start from a checkpoint trained on the training partition of the same prepared split. By default, fine-tuning uses train and validation history and learns from validation targets. Keeping the same split ensures the parent run also kept test events held out.

### Refit from scratch on train and validation

```bash
python -m src.train -cn ml1m.sasrec runtime=cpu fit_split=train_val \
  training.epochs=30 run_name=sasrec_ml1m_refit_seed42
```

Use a fixed epoch budget for refits and keep test held out. With `fit_split=train_val`, training-time validation is off by default. Later evaluation on the same validation split is marked diagnostic.

## Development

The `dev` extra installs the tools used for the local and CI checks.

```bash
python -m pytest -q
ruff check src tests
ruff format --check src tests
```

Tests use CPU fixtures. [GitHub Actions](.github/workflows/tests.yml) also builds and checks the installed wheel outside the checkout. The CLI uses [Hydra configs](configs/) and delegates to the Python APIs in [`src`](src/). See the [project license](LICENSE) and [third-party attribution](THIRD_PARTY.md).
