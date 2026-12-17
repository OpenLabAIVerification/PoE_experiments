"""CPU-only eligibility, dispatch order and restoration checks."""
import ast
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import unittest

import decode_entry
from fixture import clean, Runner


class Fake:
    def __init__(self):
        self.log = []

    def announce(self, t, sched, *, decode_entry):
        self.log.append(("announce", t, decode_entry))

    def close_entry(self, t):
        self.log.append(("close", t))
        return True


class TestEntry(unittest.TestCase):
    def test_eligibility(self):
        step, so = clean(1)
        self.assertTrue(decode_entry.stable(step, so))
        for obj, key, value in (
                (step, "rs", [1]), (step, "inject", [[0, 0, 2]]), (step, "rows", []),
                (so, "has_sync_kv_loads", True), (so, "kv_connector_metadata", None),
                (so.kv_connector_metadata, "reqs_to_fill", {"q": ([1], 16)}),
                (so.kv_connector_metadata, "sources", {"q": 2}),
                (so, "new_block_ids_to_zero", [2]), (so, "kv_cache_block_copies", [1]),
                (so, "scheduled_encoder_inputs", {1: [0]}), (so, "scheduled_spec_decode_tokens", {1: [0]}),
                (so, "total_num_scheduled_tokens", 0), (so, "num_scheduled_tokens", {1: len(step.rows)})):
            before = getattr(obj, key)
            setattr(obj, key, value)
            self.assertFalse(decode_entry.stable(step, so), key)
            if obj is not step:
                delattr(obj, key)
                self.assertFalse(decode_entry.stable(step, so), key)
            setattr(obj, key, before)

    def test_worker(self):
        cls = type("GPUModelRunner", (Runner,), {"__module__": "vllm.v1.worker.gpu_model_runner"})
        r = cls(None)
        self.assertFalse(decode_entry.supported(Runner(None)))
        self.assertFalse(decode_entry.supported(r))
        r.use_async_scheduling = False
        r.speculative_config = None
        r.cache_config = SimpleNamespace(mamba_cache_mode="none")
        self.assertTrue(decode_entry.supported(r))
        for key, value in (("use_async_scheduling", True), ("speculative_config", 1),
                           ("cache_config", SimpleNamespace(mamba_cache_mode="align")),
                           ("_model_forward", object()), ("execute_model", object()), ("_prepare_inputs", object())):
            before = vars(r).copy()
            setattr(r, key, value)
            self.assertFalse(decode_entry.supported(r), key)
            vars(r).clear()
            vars(r).update(before)

    def test_dispatch(self):
        f = Fake()
        entry = decode_entry.Entry(f)
        r = Runner(lambda x, *, value: f.log.append(("submit", x)) or value)
        step, so = clean(1)
        self.assertEqual(r._model_forward(0, value="warm"), "warm")
        with entry.installed(r):
            entry.announce(step, bytes(32), so)
            with self.assertRaises(RuntimeError):
                entry.announce(step, bytes(32), so)
            self.assertEqual(r._model_forward(1, value=2), 2)
            step.t, step.rs = 2, [1]
            entry.announce(step, bytes(32), so)
            self.assertEqual(r._model_forward(2, value=3), 3)
        self.assertNotIn("_model_forward", vars(r))
        self.assertEqual((entry.steps, entry.waits, entry.t), (1, 1, None))
        self.assertEqual(f.log, [("submit", 0), ("announce", 1, True), ("close", 1), ("submit", 1),
                                 ("announce", 2, False), ("submit", 2)])

    def test_failure_blocks_dispatch(self):
        f = Fake()
        def fail(t):
            raise RuntimeError("close failed")
        f.close_entry = fail
        entry, r = decode_entry.Entry(f), Runner(lambda: self.fail("dispatched after failed close"))
        with self.assertRaisesRegex(RuntimeError, "close failed"), entry.installed(r):
            step, so = clean(1)
            entry.announce(step, bytes(32), so)
            r._model_forward()
        self.assertNotIn("_model_forward", vars(r))

    @unittest.skipUnless(find_spec("vllm"), "vLLM sources unavailable")
    def test_installed_dispatch(self):
        # Inspect the pinned worker without importing vLLM or opening an engine.
        path = Path(find_spec("vllm").origin).parent / "v1/worker/gpu_model_runner.py"
        cls = next(node for node in ast.parse(path.read_text()).body
                   if isinstance(node, ast.ClassDef) and node.name == "GPUModelRunner")
        def calls(method, names):
            body = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method)
            return [name for _, name in sorted((node.lineno, ast.unparse(node.func))
                    for node in ast.walk(body) if isinstance(node, ast.Call) and ast.unparse(node.func) in names)]
        self.assertEqual(calls("execute_model", {"self._prepare_inputs", "self._model_forward", "self.model"}),
                         ["self._prepare_inputs", "self._model_forward"])
        self.assertEqual(calls("_model_forward", {"self.model"}), ["self.model"])


if __name__ == "__main__":
    unittest.main()
