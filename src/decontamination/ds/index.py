import json
import logging
from functools import partial
from hashlib import sha256

from datasets import Dataset
from tqdm import tqdm

from decontamination.util import NUM_PROCESSES, read_dataset as read_dataset_util
from elasticsearch import Elasticsearch, helpers

from .config import DatasetConfig, expand_datasets
from .util import (
    PROMPT_SORT_FIELD,
    PROMPT_SORT_MAPPING,
    RETRIEVAL_POLICY,
    build_default_index_name,
    create_es_connection,
    read_prompt_index,
)

log = logging.getLogger(__name__)


def create_index(
    es: Elasticsearch,
    name: str,
    revision: str | None = None,
) -> None:
    log.info("Creating a new text index: %s", name)
    mappings = {
        "_meta": {"retrieval_policy": RETRIEVAL_POLICY, "dataset_revision": revision},
        "properties": {
            "text": {"type": "text", "index": True},
            "original_id": {"type": "integer"},
            PROMPT_SORT_FIELD: PROMPT_SORT_MAPPING,
        }
    }
    # The default analyzer is a "standard" analyzer which lowercases and splits tokens on all punctuation. This is not a great choice for math and
    # coding datasets where we would lose math operators, equations get split, etc. The following custom analyzer uses a regex pattern that splits on
    # fewer characters. This is not perfect either, but is a better choice across evals.
    settings = {
        "analysis": {
            "analyzer": {
                "tulu_analyzer": {
                    "type": "pattern",
                    "pattern": '[ ,.?!:;()"-]|\\n|\\\\',
                    "lowercase": True,
                }
            }
        }
    }
    es.indices.create(index=name, mappings=mappings, settings=settings)
    log.info("Created a new text index: %s", name)


def read_dataset(
    name: str,
    subset: str | None,
    split: str,
    messages_field: str = "messages",
    query_filter: tuple[str, str] = ("role", "user"),
    query_field: str = "content",
    revision: str | None = None,
) -> Dataset:
    ds = read_dataset_util(
        name,
        subset,
        split,
        None,
        messages_field,
        revision=revision,
    )

    return ds.map(
        partial(
            map_dataset_batched,
            messages_field=messages_field,
            query_filter=query_filter,
            query_field=query_field,
        ),
        with_indices=True,
        batched=True,
        batch_size=10,
        remove_columns=ds.column_names,
        num_proc=NUM_PROCESSES,
        desc="Processing dataset to extract text and original_id",
    )


def map_dataset_batched(
    batch: dict,
    indices: list[int],
    messages_field: str = "messages",
    query_filter: tuple[str, str] = ("role", "user"),
    query_field: str = "content",
) -> dict:
    new_indices = []
    new_batch = []
    positions = []
    for idx, example in zip(indices, batch[messages_field]):
        if isinstance(example, str):
            example = json.loads(example)

        for position, message in enumerate(example):
            if message[query_filter[0]] == query_filter[1]:
                new_indices.append(idx)
                positions.append(position)
                new_batch.append(message[query_field])

    return {"original_id": new_indices, "message_position": positions, "text": new_batch}


def index_dataset(
    es: Elasticsearch,
    dataset: Dataset,
    index_name: str,
    batch_size: int = 1_000,
) -> None:
    for i in tqdm(range(0, len(dataset), batch_size), desc=f"Indexing {index_name}"):
        batch = dataset[i : i + batch_size]
        actions = (
            prompt_action(row_id, position, text)
            for row_id, position, text in zip(
                batch["original_id"], batch["message_position"], batch["text"], strict=True
            )
        )
        helpers.bulk(es, actions, index=index_name)


def prompt_action(row_id: int, position: int, text: str) -> dict:
    identity = f"{row_id}:{position}"
    digest = sha256(identity.encode("utf-8")).hexdigest()
    return {
        "_id": identity,
        "_source": {
            "text": text,
            "original_id": row_id,
            PROMPT_SORT_FIELD: f"{digest}:{identity}",
        },
    }


def finish_prompt_index(
    es: Elasticsearch, name: str, expected: int, revision: str | None = None
) -> None:
    refresh = es.indices.refresh(index=name)
    total = es.count(index=name)
    keyed = es.count(index=name, query={"exists": {"field": PROMPT_SORT_FIELD}})
    if any(response["_shards"]["failed"] for response in (refresh, total, keyed)):
        raise RuntimeError(f"Shard failure while verifying prompt index {name!r}")
    if total["count"] != expected or keyed["count"] != expected:
        raise RuntimeError(
            f"Index {name!r}: expected {expected} prompts, got {total['count']} documents "
            f"and {keyed['count']} sort keys. Rebuild under a fresh index name."
        )
    mapping = es.indices.put_mapping(
        index=name,
        meta={
            "retrieval_policy": RETRIEVAL_POLICY,
            "dataset_revision": revision,
            "prompt_count": expected,
        },
    )
    if not mapping["acknowledged"]:
        raise RuntimeError(f"Completion metadata for {name!r} was not acknowledged")
    block = es.indices.add_block(index=name, block="write")
    if not block["acknowledged"] or not block["shards_acknowledged"]:
        raise RuntimeError(f"Write block for {name!r} was not acknowledged by all shards")


def index(
    datasets: list[DatasetConfig],
    batch_size: int = 1_000,
) -> None:
    """
    Index datasets into Elasticsearch. For each dataset, if the index does not
    already exist, it will be created. Then the dataset will be read and
    indexed in batches.

    Args:
        datasets: A list of DatasetConfig objects specifying the datasets to index.
        batch_size: The number of documents to index in each batch.
    """
    es = create_es_connection()

    for dataset in expand_datasets(datasets):
        if not dataset.index_name:
            dataset.index_name = build_default_index_name(
                dataset.path, dataset.subset, dataset.split, dataset.revision
            )

        if not es.indices.exists(index=dataset.index_name):
            create_index(es, dataset.index_name, dataset.revision)

        _, prompt_count, write_blocked = read_prompt_index(es, dataset.index_name, dataset.revision)
        if write_blocked:
            if prompt_count is None:
                raise RuntimeError(f"Index {dataset.index_name!r} is blocked and incomplete")
            log.info("Reusing completed prompt index %s", dataset.index_name)
            continue

        ds = read_dataset(
            dataset.path,
            dataset.subset,
            dataset.split,
            dataset.messages_field,
            tuple(dataset.query_filter),
            dataset.query_field,
            revision=dataset.revision,
        )

        index_dataset(
            es,
            ds,
            dataset.index_name,
            batch_size,
        )
        finish_prompt_index(es, dataset.index_name, len(ds), dataset.revision)
