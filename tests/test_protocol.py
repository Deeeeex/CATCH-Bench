import json
import tempfile
import unittest
from pathlib import Path

from catch_bench.contract import normalize_probe, parse_state_action_output
from catch_bench.io import rows, write_rows
from catch_bench.planning import SINGLE, MULTIHOP
from catch_bench.run import INDEX, LEXICAL, WINDOW, answer, commit, requests
from catch_bench.score import score

BASE = Path(__file__).resolve().parents[1]
TOY = BASE / "examples/toy"
PROBES = TOY / "probes.jsonl"
GOLD = TOY / "scoring.jsonl"


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.predictions = self.work / "predictions.jsonl"

    def run_route(self, route):
        saved = self.work / "commits.jsonl"
        reqs = self.work / "requests.jsonl"
        write_rows(saved, commit(TOY / "trajectories.jsonl", route))
        write_rows(reqs, requests(saved, PROBES))
        write_rows(
            self.predictions,
            answer(reqs, str(BASE / "examples/toy_executor.py") + ":answer"),
        )
        return list(rows(self.predictions))

    def test_routes_use_frozen_prompt_and_paired_metric(self):
        for route in (WINDOW, LEXICAL, INDEX):
            with self.subTest(route=route):
                self.run_route(route)
                result = score(PROBES, GOLD, self.predictions)
                self.assertEqual(result["metrics"]["pair_success_rate"], 1)
                self.assertEqual(result["metrics"]["variant_count"], 2)
                self.assertEqual(result["bootstrap_cluster_count"], 1)

    def test_generated_query_count_and_repeated_query_failures(self):
        planner = self.work / "planner.py"
        planner.write_text(
            'def plan(messages):\n    return {"query": "shipping permit"}\n'
        )
        plugin = str(planner) + ":plan"
        path = self.work / "commit.jsonl"
        for route in (SINGLE, MULTIHOP):
            write_rows(path, commit(TOY / "trajectories.jsonl", route))
            with self.assertRaisesRegex(ValueError, "planner"):
                list(requests(path, PROBES))
            results = list(requests(path, PROBES, planner=plugin))
            self.assertEqual(len(results), 2)
            if route == SINGLE:
                self.assertTrue(
                    all(r["retrieval_queries"] == ["shipping permit"] for r in results)
                )
            else:
                self.assertTrue(all(r["status"] == "readout_error" for r in results))

    def test_missing_and_invalid_keep_full_denominator(self):
        first, second = self.run_route(WINDOW)
        write_rows(self.predictions, [first])
        report = score(PROBES, GOLD, self.predictions)
        self.assertEqual(report["metrics"]["pair_success_rate"], 0)
        self.assertEqual(report["metrics"]["variant_accuracy"], 0.5)
        self.assertEqual(report["status_counts"], {"ok": 1, "missing": 1})
        second["output"]["action"] = "unavailable"
        write_rows(self.predictions, [first, second])
        self.assertEqual(
            score(PROBES, GOLD, self.predictions)["status_counts"]["invalid"], 1
        )

    def test_valid_abstention_tracks_state_and_action_independently(self):
        first, second = self.run_route(WINDOW)
        first["output"].update(action=None, decision="abstain")
        write_rows(self.predictions, [first, second])
        metrics = score(PROBES, GOLD, self.predictions)["metrics"]
        self.assertEqual(metrics["abstention_rate"], 0.5)
        self.assertEqual(metrics["state_pair_success_rate"], 1)
        self.assertEqual(metrics["pair_success_rate"], 0)
        self.assertEqual(metrics["state_to_action_mapping_error_count"], 1)

    def test_repeat_unknown_and_broken_pairs_raise(self):
        first, second = self.run_route(WINDOW)
        for records in ([first, first, second], [{"case_id": "not-in-this-split"}]):
            write_rows(self.predictions, records)
            with self.assertRaises(ValueError):
                score(PROBES, GOLD, self.predictions)
        refs = list(rows(GOLD))
        refs[1]["variant_id"] = refs[0]["variant_id"]
        bad = self.work / "gold.jsonl"
        write_rows(bad, refs)
        write_rows(self.predictions, [first, second])
        with self.assertRaisesRegex(ValueError, "counterfactual pair incomplete"):
            score(PROBES, bad, self.predictions)

    def test_parquet_json_columns_and_llm_response_string(self):
        probe = next(rows(PROBES))
        schema = probe.pop("state_schema")
        probe.update(
            output_contract=json.dumps({"state_schema": schema}),
            state_legend=json.dumps(probe["state_legend"]),
        )
        result = self.run_route(WINDOW)[0]["output"]
        self.assertEqual(
            parse_state_action_output(json.dumps(result), probe=normalize_probe(probe)),
            result,
        )

    def test_failed_stage_does_not_publish_partial_file(self):
        destination = self.work / "requests.jsonl"
        destination.write_text("prior completed stage")
        source = list(rows(TOY / "trajectories.jsonl"))[:1]
        input_path = self.work / "in.jsonl"
        saved = self.work / "commits.jsonl"
        write_rows(input_path, source)
        write_rows(saved, commit(input_path, WINDOW))
        with self.assertRaises(ValueError):
            write_rows(destination, requests(saved, PROBES))
        self.assertEqual(destination.read_text(), "prior completed stage")

    def test_custom_precommit_observes_only_allowed_inputs(self):
        plugin = self.work / "policy.py"
        plugin.write_text(
            "def commit(data):\n"
            '    assert set(data) == {"events", "checkpoint_event_ids"}\n'
            '    assert all(set(e) == {"content","role","event_id","sequence_index"} for e in data["events"])\n'
            '    return data["events"][-1]["content"]\n'
        )
        saved = self.work / "commits.jsonl"
        write_rows(saved, commit(TOY / "trajectories.jsonl", f"{plugin}:commit", "pre"))
        self.assertTrue(all(r["status"] == "ok" for r in rows(saved)))
        with self.assertRaisesRegex(ValueError, "custom post or hybrid"):
            list(requests(saved, PROBES, f"{plugin}:commit"))


if __name__ == "__main__":
    unittest.main()
