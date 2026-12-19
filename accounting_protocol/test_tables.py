"""CPU regression tests for the provenance table. Run with python test_tables.py."""
from pathlib import Path
import unittest

import tables


class Provenance(unittest.TestCase):
    def test_summary_sources(self):
        cases = {
            "fa3_stop/memcheck01.json": {"fa3_stop/memcheck.py"},
            "gemm_schedules/memcheck01.json": {"fa3_stop/memcheck.py"},
            "fast_start/memcheck.json": {"fast_start/memcheck.py"},
            "interrupt_lab/decode_entry/historical.json": {"interrupt_lab/decode_entry/history.py"},
            "interrupt_lab/graph_gaps/decode.json": {"interrupt_lab/graph_gaps/reduce.py", "commit_time/cpu/kernels.py"},
        }
        for path, sources in cases.items():
            with self.subTest(path=path):
                row = tables.load(Path(__file__).parent / "results" / path)
                meta = tables.row_meta(row, path)
                self.assertEqual(tables.code_check(meta), dict.fromkeys(sources, True))
                self.assertIsInstance(row["script_sha256"], str)

    def test_changed_script_is_reported(self):
        row = {"script_sha256": "0" * 64}
        meta = tables.row_meta(row, "fa3_stop/memcheck01.json")
        self.assertEqual(tables.code_check(meta), {"fa3_stop/memcheck.py": False})
        with self.assertRaises(ValueError):
            tables.row_meta(row, "unknown.json")

    def test_nested_hash_maps(self):
        meta = {"script_sha256": {"src/account.py": "0" * 64}}
        for key in ("meta", "harness_meta"):
            self.assertIs(tables.row_meta({key: meta}), meta)
        self.assertIsNone(tables.row_meta({"runs": []}))


if __name__ == "__main__":
    unittest.main()
