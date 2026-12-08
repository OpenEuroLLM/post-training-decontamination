import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from unittest.mock import Mock, patch
from uuid import uuid4

from datasets import Dataset
from elasticsearch import Elasticsearch, helpers

from decontamination.ds.config import DatasetConfig
from decontamination.ds.index import (
    create_index,
    finish_prompt_index,
    index,
    index_dataset,
    map_dataset_batched,
    prompt_action,
)
from decontamination.ds.search import _search_hits
from decontamination.ds.util import read_prompt_index


class PromptIndexTest(unittest.TestCase):
    def test_identity_preserves_positions_and_duplicate_text(self):
        user = {"role": "user", "content": "duplicate"}
        assistant = {"role": "assistant", "content": "skip"}
        data = map_dataset_batched({"messages": [[user, assistant, user], [user]]}, [7, 8])
        self.assertEqual(data["original_id"], [7, 7, 8])
        self.assertEqual(data["message_position"], [0, 2, 0])
        self.assertEqual(prompt_action(7, 2, "duplicate"), {
            "_id": "7:2",
            "_source": {
                "text": "duplicate",
                "original_id": 7,
                "prompt_sort_key": f"{sha256(b'7:2').hexdigest()}:7:2",
            },
        })

    @patch("decontamination.ds.index.helpers.bulk")
    def test_retry_replays_the_same_document_ids(self, bulk):
        dataset = Dataset.from_dict({
            "original_id": [7, 7, 8], "message_position": [0, 2, 0], "text": ["duplicate"] * 3,
        })
        written = {}
        attempts = 0

        def write(es, actions, *, index):
            nonlocal attempts
            attempts += 1
            for doc in actions:
                written[doc["_id"]] = doc["_source"]
                if attempts == 1:
                    raise RuntimeError("interrupted bulk request")

        bulk.side_effect = write
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            index_dataset(Mock(), dataset, "training", batch_size=2)
        index_dataset(Mock(), dataset, "training", batch_size=2)
        self.assertEqual(set(written), {"7:0", "7:2", "8:0"})

    def test_legacy_mapping_rejected(self):
        es = Mock()
        es.indices.get.return_value = {"legacy": {"mappings": {}}}
        with self.assertRaisesRegex(ValueError, "legacy schema"):
            read_prompt_index(es, "legacy")

    def test_wrong_dataset_revision_rejected(self):
        es = Mock()
        es.indices.get.return_value = {"training": {"mappings": {
            "_meta": {"retrieval_policy": "prompt_sha256_v1", "dataset_revision": "old"},
            "properties": {"prompt_sort_key": {"type": "keyword"}},
        }}}
        with self.assertRaisesRegex(ValueError, "different dataset revision"):
            read_prompt_index(es, "training", "new")

    @unittest.skipUnless(os.getenv("DECONTAMINATION_TEST_ES_URL"), "requires disposable Elasticsearch")
    def test_top_k_is_identical_across_rebuilds(self):
        revision = "frozen-revision"
        phrase = "alpha bravo charlie delta echo foxtrot golf hotel"
        rare = "another separate matching phrase over several other tokens"
        actions = [prompt_action(i // 2, i % 2, phrase) for i in range(24)]
        actions += [prompt_action(12, 0, rare)]
        expected = sorted(
            (f"{i // 2}:{i % 2}" for i in range(24)),
            key=lambda identity: (sha256(identity.encode()).hexdigest(), identity),
        )[:10]

        with Elasticsearch(os.environ["DECONTAMINATION_TEST_ES_URL"]) as es:
            for docs in (actions, actions[::-1]):
                name = f"prompt-sort-test-{uuid4().hex}"
                try:
                    if docs is actions:
                        config = DatasetConfig(
                            None, None, "fixture", None, "train", index_name=name, revision=revision
                        )
                        dataset = Dataset.from_dict({
                            "original_id": [i // 2 for i in range(len(docs))],
                            "message_position": [i % 2 for i in range(len(docs))],
                            "text": [doc["_source"]["text"] for doc in docs],
                        })
                        with (
                            patch("decontamination.ds.index.create_es_connection", return_value=es),
                            patch("decontamination.ds.index.read_dataset", return_value=dataset) as load,
                        ):
                            index([config], batch_size=8)
                            index([config], batch_size=8)
                            self.assertEqual(load.call_count, 1)
                    else:
                        create_index(es, name, revision)
                        helpers.bulk(es, docs, index=name)
                        finish_prompt_index(es, name, len(actions), revision)
                    self.assertEqual(read_prompt_index(es, name, revision)[1:], (len(actions), True))
                    with ThreadPoolExecutor(max_workers=2) as executor:
                        for batch_size in (1, 2):
                            hits = dict(_search_hits(
                                es, name, [phrase, rare, "missing"], 10, batch_size,
                                executor=executor, requests_in_flight=2,
                            ))
                            self.assertEqual([hit["_id"] for hit in hits[phrase]], expected)
                            self.assertEqual([hit["_id"] for hit in hits[rare]], ["12:0"])
                            self.assertEqual(hits["missing"], [])
                finally:
                    es.indices.delete(index=name, ignore_unavailable=True)
