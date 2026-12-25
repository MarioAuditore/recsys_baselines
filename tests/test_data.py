import csv
import gzip
import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy import sparse

from src.config import compose
from src.data import PreparedDataset, prepare
from src.data.batches import graph_batches, sample_negatives, sequence_batches
from src.data.sources import normalize, raw_events, source_url


def test_split_mapping_repeats_and_threshold(prepared):
    dataset, _ = prepared
    train, val, test = [dataset.split(name) for name in ["train", "val", "test"]]
    assert train.timestamp.max() < val.timestamp.min() < test.timestamp.min()
    assert list(train.columns) == ["timestamp", "item_id", "user_id"]
    assert set(train.item_id) == set(range(dataset.n_items))
    assert set(train.user_id) == set(range(dataset.n_users))
    assert train.duplicated().sum() == 1
    stats = dataset.metadata["train_statistics"]
    assert stats["duplicate_timestamp_user_item_events"] == 1
    assert stats["repeated_pair_events"] == len(train) - len(
        train.drop_duplicates(["user_id", "item_id"])
    )
    assert stats["history_length"]["max"] == 9
    assert dataset.metadata["counts"]["rating_removed"] == 1
    assert dataset.metadata["splits"]["test"]["unknown_items"] == 1
    assert dataset.metadata["splits"]["test"]["unknown_users"] == 1
    assert dataset.metadata["splits"]["test"]["excluded_union"] == 2


def test_history_shared_truncation_and_refit(prepared):
    dataset, _ = prepared
    hist = dataset.history("train", 3)
    refit = dataset.history("train_val", 3)
    assert hist.full is dataset.split("train")
    for user in hist.users:
        np.testing.assert_array_equal(
            hist.sequence(user),
            dataset.split("train").query("user_id==@user").item_id.to_numpy()[-3:],
        )
        both = (
            pd.concat([dataset.split("train"), dataset.split("val")])
            .query("user_id==@user")
            .sort_values("timestamp", kind="stable")
        )
        np.testing.assert_array_equal(refit.sequence(user), both.item_id.to_numpy()[-3:])
    assert hist.fingerprint != refit.fingerprint
    assert hist.popularity.sum() == len(hist.events)
    assert np.all(hist.matrix.data == 1)


def test_sequence_batches_offer_a_full_window_and_align_target_mask(prepared):
    dataset, _ = prepared
    history = dataset.history(max_seq_length=3)
    user = history.users[0]
    window = dataset.split("train").query("user_id == @user").item_id.to_numpy()[-4:]
    mask = np.zeros(len(history.events), dtype=bool)
    mask[history.offsets[user]] = True

    inputs, targets = next(sequence_batches(history, len(history.users), "cpu", target_mask=mask))
    row, col = (targets != history.n_items).nonzero(as_tuple=True)
    assert col.tolist() == [0]
    np.testing.assert_array_equal(inputs[row].numpy()[0], window[:-1])
    assert targets[row, col].tolist() == [window[1]]


def test_checksum_catches_modified_data(prepared):
    dataset, _ = prepared
    with (dataset.path / "train.csv").open("a") as stream:
        stream.write("1,0,0\n")
    with pytest.raises(ValueError, match="checksum"):
        dataset.split("train")


@pytest.mark.parametrize("distribution", ["uniform", "popularity"])
def test_graph_negative_sampling_respects_active_catalog_and_weights(distribution):
    items = np.array([0, 2, 4, 7])
    popularity = np.array([1, 0, 3, 0, 7, 0, 0, 9])
    rows = [0, 1, 1, 1, 2, 2, 2, 2]
    cols = [2, 0, 2, 7, 0, 2, 4, 7]
    history = SimpleNamespace(
        items=items,
        popularity=popularity,
        matrix=sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(3, 8)),
    )
    np.random.seed(17)
    samples = sample_negatives([0, 1, 0], history, 4000, distribution, alpha=1.0)
    assert samples.shape == (3, 4000)
    assert (samples[1] == 4).all()
    allowed = np.array([0, 4, 7])
    counts = np.bincount(samples[[0, 2]].ravel(), minlength=8)
    assert counts[allowed].sum() == 8000
    expected = popularity[allowed] / popularity[allowed].sum()
    if distribution == "uniform":
        expected = np.full(3, 1 / 3)
    np.testing.assert_allclose(counts[allowed] / 8000, expected, atol=0.025)
    with pytest.raises(ValueError, match="no unobserved negative candidates"):
        sample_negatives([2], history, 1, distribution)


def test_adapters_and_thresholds(tmp_path):
    ml = tmp_path / "ml.zip"
    with zipfile.ZipFile(ml, "w") as archive:
        archive.writestr("ml-1m/ratings.dat", "1::2::4::100\n")
    assert list(raw_events({"source": "ml1m", "input_path": str(ml)})) == [
        (100, "2", "1", 4.0, None)
    ]
    amazon = tmp_path / "reviews.jsonl.gz"
    with gzip.open(amazon, "wt") as stream:
        stream.write(
            json.dumps(
                {
                    "sort_timestamp": 123,
                    "parent_asin": "parent",
                    "asin": "variant",
                    "user_id": "u",
                    "rating": 4,
                }
            )
            + "\n"
        )
    assert list(raw_events({"source": "amazon", "input_path": str(amazon)}))[0][:4] == (
        123,
        "parent",
        "u",
        4,
    )
    yambda = tmp_path / "listens.parquet"
    pq.write_table(
        pa.table(
            {
                "uid": [1, 1, 1],
                "item_id": [2, 2, 3],
                "timestamp": [5, 5, 6],
                "played_ratio_pct": [50, 51, 99],
            }
        ),
        yambda,
    )
    cfg = {
        "source": "yambda",
        "event": "listens",
        "input_path": str(yambda),
        "timestamp_scale": 1000,
    }
    output = tmp_path / "normalized.csv"
    unfiltered = compose(config_name="yambda50m_listens.dataset")
    filtered = compose(config_name="yambda_50m_listens_filter.dataset")
    counts = normalize(cfg, output, unfiltered["preparation"])
    assert counts["accepted"] == 3 and counts["listen_removed"] == 0
    counts = normalize(cfg, output, filtered["preparation"])
    assert counts["accepted"] == 2
    with output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["timestamp"] == "5000"
    counts = normalize(cfg, output, filtered["preparation"] | {"listen_operator": "ge"})
    assert counts["accepted"] == 3


@pytest.mark.parametrize("column", ["uid", "item_id"])
def test_yambda_rejects_null_ids(column, tmp_path):
    path = tmp_path / "listens.parquet"
    events = {"uid": [1, 2], "item_id": [2, 3], "timestamp": [5, 6], "played_ratio_pct": [99, 99]}
    events[column][1] = None
    pq.write_table(pa.table(events), path)
    config = compose(config_name="yambda50m_listens.dataset")
    config["dataset"]["input_path"] = str(path)
    with pytest.raises(ValueError, match="Missing required field in source event 1"):
        normalize(config["dataset"], tmp_path / "normalized.csv", config["preparation"])


@pytest.mark.parametrize(
    ("name", "category"),
    [
        ("amazon_beauty", "Beauty_and_Personal_Care"),
        ("amazon_clothing", "Clothing_Shoes_and_Jewelry"),
        ("amazon_sports", "Sports_and_Outdoors"),
    ],
)
def test_amazon_5core_ratings(name, category, tmp_path):
    config = compose(config_name=f"{name}.dataset")
    dataset = config["dataset"]
    assert source_url(dataset).endswith(f"/benchmark/5core/rating_only/{category}.csv.gz")
    sample = tmp_path / f"{category}.csv.gz"
    with gzip.open(sample, "wt") as stream:
        stream.write(
            "user_id,parent_asin,rating,timestamp\nu1,i1,4.0,1588615855070\nu2,i2,3.0,1588615855071\n"
        )
    dataset["input_path"] = str(sample)
    output = tmp_path / "normalized.csv"
    counts = normalize(dataset, output, config["preparation"])
    assert counts["accepted"] == 2 and counts["rating_removed"] == 0
    filtered = compose(config_name=f"{name}_filter.dataset")
    counts = normalize(dataset, output, filtered["preparation"])
    assert counts["raw"] == 2 and counts["rating_removed"] == 1
    with output.open() as stream:
        assert list(csv.DictReader(stream)) == [
            {"timestamp": "1588615855070", "item_key": "i1", "user_key": "u1", "event_order": "0"}
        ]


def test_same_timestamp_never_crosses_splits(prepared):
    dataset, _ = prepared
    sets = [set(dataset.split(s).timestamp) for s in ["train", "val", "test"]]
    assert not (sets[0] & sets[1] or sets[1] & sets[2] or sets[0] & sets[2])


def test_leave_one_out_keeps_source_order_and_tracks_validation_targets(tmp_path):
    raw = tmp_path / "events.csv"
    raw.write_text(
        "timestamp,item_id,user_id,rating\n"
        "20,a,u1,5\n10,b,u1,5\n20,b,u1,5\n20,a,u1,5\n"
        "9,c,u2,5\n10,b,u2,5\n11,c,u2,5\n12,unseen,u2,5\n"
        "1,a,short,5\n2,b,short,5\n"
    )
    config = compose(["preparation.split_strategy=leave_one_out"], config_name="csv.dataset")
    config["dataset"].update(input_path=str(raw), path=str(tmp_path / "loo"))
    options = config["preparation"]
    with pytest.raises(ValueError, match="preparation.boundaries=null"):
        prepare(config["dataset"], options | {"boundaries": [10, 20]})
    manifest = prepare(config["dataset"], options)
    assert manifest["split_strategy"] == "leave_one_out" and manifest["boundaries"] is None
    assert manifest["counts"]["insufficient_history_events"] == 2
    assert manifest["splits"]["test"]["unknown_items"] == 1
    dataset = PreparedDataset(config["dataset"]["path"])
    assert dataset.split("train").to_numpy().tolist() == [
        [10, 1, 0],
        [20, 0, 0],
        [9, 2, 1],
        [10, 1, 1],
    ]
    assert dataset.split("val").to_numpy().tolist() == [[20, 1, 0], [11, 2, 1]]
    assert dataset.split("test").to_numpy().tolist() == [[20, 0, 0]]

    history = dataset.history("train_val", max_seq_length=3)
    assert history.validation_mask.tolist() == [False, False, True, False, False, True]
    batches = sequence_batches(history, 2, "cpu", target_mask=history.validation_mask)
    _, targets = next(batches)
    assert sorted(targets.tolist()) == [[dataset.n_items, 1], [dataset.n_items, 2]]
    batches = graph_batches(history, 2, "cpu", {"count": 1}, target_mask=history.validation_mask)
    users, positives, _ = next(batches)
    assert sorted(zip(users.tolist(), positives.tolist(), strict=True)) == [(0, 1), (1, 2)]
