import contextlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from catch_bench import external, persistent
from catch_bench.acon import ACON
from catch_bench.baselines import render_events
from catch_bench.io import rows, write_rows
from catch_bench.planning import INDEX_MULTIHOP
from catch_bench.run import commit, requests
from catch_bench.summary import ROLLING, MISSION, STRUCTURED, summarize

TOY = Path(__file__).resolve().parents[1] / "examples/toy"


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.case = next(rows(TOY / "trajectories.jsonl"))
        self.events = self.case["events"]

    def test_rolling_checkpoint_timing_and_pinned_mission(self):
        for route in (ROLLING, MISSION):
            seen = []

            def compress(messages):
                seen.append(messages[1]["content"])
                return f"checkpoint {len(seen)}"

            self.assertEqual(summarize(self.case, route, compress), "checkpoint 2")
            self.assertIn(self.events[0]["content"], seen[0])
            self.assertNotIn(self.events[-1]["content"], seen[0])
            self.assertIn("checkpoint 1", seen[1])
            self.assertIn(self.events[-1]["content"], seen[1])
            self.assertEqual(self.events[0]["content"] in seen[1], route == MISSION)

    def test_structured_source_id_validation(self):
        def respond(event):
            return {
                "schema_version": "catch_structured_causal_state_v1",
                "records": [
                    {
                        "kind": "fact",
                        "status": "active",
                        "statement": "Permit is valid.",
                        "scope": "shipping",
                        "source_event_ids": [event],
                    }
                ],
            }

        shown = self.events[0]["event_id"]
        self.assertEqual(
            json.loads(
                summarize(self.case, STRUCTURED, lambda _: respond("event=" + shown))
            )["records"][0]["source_event_ids"],
            [shown],
        )
        with self.assertRaises(ValueError):
            summarize(self.case, STRUCTURED, lambda _: respond("unseen"))

    @unittest.skipUnless(importlib.util.find_spec("rank_bm25"), "optional BM25 package")
    def test_bm25_actual_package(self):
        self.assertEqual(
            external.bm25_artifact(query="permit shipping", events=self.events),
            render_events(self.events),
        )

    @unittest.skipUnless(
        os.environ.get("CATCH_ACON_PATH"), "optional pinned ACON templates"
    )
    def test_acon_with_real_templates(self):
        seen = []

        def compress(messages):
            seen.append(messages)
            return "# History Summary\nVerified summary."

        result = summarize(self.case, ACON, compress)
        self.assertEqual(len(seen), 2)
        self.assertIn("<PREVIOUS_SUMMARY>\nVerified summary.", seen[1][1]["content"])
        self.assertIn("<PRESERVED_RECENT_TURNS>", result)
        self.assertIn(self.events[-1]["content"], result)

    def test_index_multihop_uses_index_then_evidence_previews(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            plugin = root / "planner.py"
            plugin.write_text(
                "import json\ndef plan(messages):\n"
                '    text = messages[1]["content"]\n'
                '    assert "Committed query-independent event index:" in text\n'
                '    prior = json.loads(text.split("Earlier retrieval queries:\\n")[1].split("\\n\\n")[0])\n'
                '    assert bool(prior) == ("Evidence preview retrieved by earlier queries:" in text)\n'
                '    return {"query": f"round-{len(prior)}"}\n'
            )
            saved = root / "commits.jsonl"
            write_rows(saved, commit(TOY / "trajectories.jsonl", INDEX_MULTIHOP))
            result = list(
                requests(saved, TOY / "probes.jsonl", planner=str(plugin) + ":plan")
            )
            self.assertTrue(
                all(
                    r["retrieval_queries"]
                    == ["round-0", "round-1", "round-2", "round-3"]
                    for r in result
                )
            )

    def test_mem0_per_case_snapshot_and_readout_copy(self):
        class FakeMemory:
            def __init__(self, directory, calls):
                self.path = directory / "values"
                self.calls = calls

            def add(self, text, *, run_id, metadata):
                self.calls.append(1)
                with self.path.open("a") as handle:
                    handle.write(
                        json.dumps([run_id, metadata["checkpoint_index"], text]) + "\n"
                    )

            def search(self, question, *, filters, limit):
                assert filters == {"run_id": self_case["case_id"]} and limit == 50
                records = self.path.read_text().splitlines()
                self.path.write_text("readout touched its copy")
                return {"results": [{"memory": str(len(records))}]}

        @contextlib.contextmanager
        def fake_open(directory):
            calls = []
            yield FakeMemory(directory, calls), calls

        self_case = self.case
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(os.environ, CATCH_MEM0_DIR=root),
            patch.object(persistent, "_open", fake_open),
        ):
            store = persistent.ingest(self.case["case_id"], self.case)
            self.assertEqual(
                persistent.readout(self.case["case_id"], store, "probe"),
                "[MEM0 RESULT 1]\n2",
            )
            self.assertEqual(
                len(
                    (Path(root) / store["snapshot"] / "values").read_text().splitlines()
                ),
                2,
            )
