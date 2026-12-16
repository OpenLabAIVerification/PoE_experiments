"""Cross-check kvtrace1 and kvtrace2 placement against declared input and accepted output IDs."""

from __future__ import annotations

import numpy as np

from kvproof.replay import Replay, TraceError, _integer


class Transcript:
    """Check a fixed-length, non-speculative token transcript. See docs/transcript.md."""

    def __init__(self, header: dict, requests: list):
        self.replay = Replay(header)
        self._tokens: dict[int, list[int]] = {}
        self._target: dict[int, int] = {}
        self._sealed = False
        # Exact prefix identities, interned lazily at complete block boundaries.
        self._index: dict[tuple[int, tuple[int, ...]], int] = {}
        self._chains: dict[int, list[int]] = {}
        if not isinstance(requests, list):
            raise TraceError("requests must be a list")
        for request in requests:
            if not isinstance(request, list) or len(request) != 4:
                raise TraceError("expected [request, arrival, prompt_ids, output_limit]")
            req, arrival, prompt, limit = request
            _integer(req, "request id", 1)
            _integer(arrival, "arrival")
            _integer(limit, "output limit", 1)
            if req in self._tokens:
                raise TraceError("duplicate request declaration")
            if not isinstance(prompt, list) or not prompt:
                raise TraceError("expected a nonempty prompt")
            self._tokens[req] = [_integer(token, "prompt token") for token in prompt]
            self._target[req] = len(prompt) + limit

    def _open_request(self, req: int) -> int:
        if req not in self._tokens:
            raise TraceError(f"undeclared request {req}")
        available = len(self._tokens[req])
        if available == self._target[req]:
            raise TraceError(f"request {req} has already completed its output")
        return available

    def _prefix(self, req: int, logical: int) -> int:
        """Exact identity of all tokens through this block, including earlier blocks."""
        size = self.replay.block_size
        tokens = self._tokens[req]
        if (logical + 1) * size > len(tokens):
            raise TraceError(f"prefix exceeds available tokens for request {req}")
        chain = self._chains.setdefault(req, [])
        while len(chain) <= logical:
            start = len(chain) * size
            key = (chain[-1] if chain else 0, tuple(tokens[start : start + size]))
            chain.append(self._index.setdefault(key, len(self._index) + 1))
        return chain[logical]

    def _check(
        self, event: dict, prefixes: list[tuple[int, int, int, np.ndarray]], outputs: dict
    ) -> None:
        for req, _, _ in event["bind"]:
            self._open_request(req)
        for req, start, count, _ in event["restore"]:
            if start + count > self._open_request(req):
                raise TraceError(f"restore exceeds available tokens for request {req}")

        # The output of this step cannot be an input to any write in the step.
        due = set()
        for req, start, count in event["write"]:
            available = self._open_request(req)
            if start + count > available:
                raise TraceError(f"write exceeds available tokens for request {req}")
            if start + count == available:
                due.add(req)
        if due != outputs.keys():
            raise TraceError(f"expected output requests {sorted(due)}, got {sorted(outputs)}")

        for req, logical, _, rows in prefixes:
            self._open_request(req)
            expected = self._prefix(req, logical)
            for writer in set(rows[:, 1].tolist()):
                if self._prefix(writer, logical) != expected:
                    raise TraceError(f"cached prefix mismatch for request {req}, block {logical}")

    def apply(self, event: dict, accepted: list) -> None:
        """Accept exactly the outputs due at this boundary, in any order."""
        if self._sealed:
            raise TraceError("transcript already finished")
        if not isinstance(accepted, list):
            raise TraceError("accepted must be a list")
        outputs: dict[int, int] = {}
        for pair in accepted:
            if not isinstance(pair, list) or len(pair) != 2:
                raise TraceError("expected [request, output_token_id]")
            req = _integer(pair[0], "request id", 1)
            self._open_request(req)
            if req in outputs:
                raise TraceError("duplicate accepted output for one request")
            outputs[req] = _integer(pair[1], "output token")
        self.replay.apply(event, check=lambda e, p: self._check(e, p, outputs))
        for req, token in outputs.items():
            self._tokens[req].append(token)

    def finish(self) -> None:
        """Require complete generation and release of every mapping, then seal."""
        for req, target in self._target.items():
            if len(self._tokens[req]) != target:
                raise TraceError(f"request {req} has unfinished output")
        if self.replay.has_mappings:
            raise TraceError("terminal event must release every request")
        self._sealed = True
