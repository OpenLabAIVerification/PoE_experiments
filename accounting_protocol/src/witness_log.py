"""The rules over the witness's log, checked offline (SPEC 8.1; amendments 1 and 3 of section 13).

The witness logs every message and checks framing only (witness.Witness). Indices, order and the reply's fit to the
witness's view are checked here, from the log alone. A log is a list of entries in the format of SPEC 6.5
(Witness.entries) or a sealed file (read). Every violation raises verify.Reject.

    state(log)                  the order rules; chain values, the layout commitment, announcements, each
                                challenge's view
    view(log, cid)              the witness's view of one challenge, from the log up to its draw
    challenge_record(log, cid)  view + the reply rules, in the shape verify.challenge_record takes
    log_view(log)               chain values, announcements and every challenge's record (Witness.log())
    read(path, receipt)         the strict reader of a sealed file (its path or bytes)
    commitments_only(path)      C5: every field of every line of a sealed file is of its class (CLASS)
    seal(entries)               the sealed file of an in-process witness's entries, and its receipt
"""
import hashlib
import io
import json
import os
import struct

import witness as W
from verify import Reject

FIELDS = {"plan": ("version", "rate_hz", "kind", "m", "reply_timeout_ns", "test"),
          "genesis": ("R", "L", "t_ns"),
          "sched": ("t", "j", "S", "t_ns"),
          "commit": ("t", "R", "t_ns"),
          "nonce": ("cid", "nonce", "scheduled_ns", "t_ns"),
          "reply": ("cid", "reply", "t_ns"),
          "missed": ("cid", "t_ns"),
          "draw": ("cid", "nonce2", "t_ns"),
          "stray": ("raw", "t_ns")}
CLOSE = ("entries", "sha256")                                      # the close line (read)
HEX = dict(R=32, L=32, S=32, nonce=32, nonce2=32, reply=64, raw=1 + W.FRAMES[b"R"].size, sha256=32)  # bytes behind each hex field
COUNTS = {"t", "j", "m", "cid", "scheduled_ns", "t_ns", "entries"}
PROVER = {"genesis", "sched", "commit", "reply", "stray"}          # the prover's messages
KINDS = ("lane128", "kb")                                          # challenge kinds (chal_kb.kind)
# C5, no plaintext reaches the verifier: every field of every line of the log (SPEC 6.5) is of one of these classes,
# with its fixed size; nothing else (no slot list, label, record, token, key or tensor bytes). Checked on every entry
# (_entry) and on every line of a sealed file, the close line included (commitments_only).
CLASS = dict(type="line type", R="commitment", L="commitment", S="commitment", nonce="nonce", nonce2="nonce", reply="reply",
             raw="reply frame", sha256="seal", t="index", j="index", cid="index", entries="index", t_ns="time",
             scheduled_ns="time", version="plan", rate_hz="plan", kind="plan", m="plan", reply_timeout_ns="plan",
             test="plan")
assert set(CLASS) == {"type", *CLOSE, *(k for f in FIELDS.values() for k in f)}, "a log field without a class"


def _hex(v, n):
    try:
        return isinstance(v, str) and len(bytes.fromhex(v)) == n and bytes.fromhex(v).hex() == v
    except ValueError:
        return False


def _field_ok(k, v):
    """One field against its class (CLASS): bytes as lowercase hex of the class's size (a stray's raw bytes are a reply
    frame: the type byte R, the challenge id, the 64 reply bytes), indices and times as non-negative integers, plan
    fields as declared (version, kind, rate, m, reply timeout, test flag)."""
    c = CLASS.get(k)
    if c is None:
        return False
    if k in HEX:
        return _hex(v, HEX[k]) and (k != "raw" or v[:2] == b"R".hex())
    if k in COUNTS:
        return type(v) is int and v >= 0                 # m = 0: no draw (SPEC 6.4, since 2026-12-15 night)
    if k == "version":
        return v == W.VERSION
    if k == "kind":
        return v in KINDS
    if k == "rate_hz":
        return type(v) in (int, float) and 0 < v < float("inf")
    if k == "reply_timeout_ns":
        return v is None or type(v) is int and v > 0
    if k == "test":
        return type(v) is bool
    return c == "line type" and (v in FIELDS or v == "close")


def _entry(e):
    """Framing of one entry: a known type, exactly its fields, each of its class (CLASS: counts as non-negative
    integers, bytes as lowercase hex of the right length, a plan of this version)."""
    if not isinstance(e, dict) or e.get("type") not in FIELDS or set(e) != {"type", *FIELDS[e["type"]]}:
        raise Reject(f"witness log: malformed entry {str(e)[:80]}")
    for k, v in e.items():
        if not _field_ok(k, v):
            raise Reject("witness log: plan" if e["type"] == "plan" else f"witness log: field {k} of a {e['type']} entry")


def _encoded(e):
    """witness.encoded(e), or None for a value nested too deeply to encode (no canonical line has nesting)."""
    try:
        return W.encoded(e)
    except (ValueError, RecursionError):
        return None


def _lines(src):
    """The lines of a sealed file given as its path or as its bytes (an evidence file carries the bytes)."""
    if isinstance(src, (bytes, bytearray)):
        return io.BytesIO(src).readlines()                         # split as a file is: at b"\n" only
    with open(src, "rb") as f:
        return f.readlines()


def seal(entries_):
    """The sealed file of these entries (witness.encoded lines, then the close line, as witness_proc.worker writes
    it): (bytes, receipt). For the in-process witness."""
    body = b"".join(W.encoded(e) for e in entries_)
    rc = hashlib.sha256(body).hexdigest()
    return body + W.encoded(dict(type="close", entries=len(entries_), sha256=rc)), rc


def commitments_only(path):
    """C5 over a sealed file as it is shipped (its path or bytes): every line a canonical JSON object of a known type
    (SPEC 6.5, or the close line) with exactly that type's fields, each of its class (CLASS). The seal itself is
    read's. Returns {line type: count}; raises Reject otherwise."""
    seen = {}
    for line in _lines(path):
        try:
            e = json.loads(line)
        except (ValueError, RecursionError):              # RecursionError: nesting deeper than the parser's limit
            raise Reject("witness log: a line is not JSON") from None
        if not isinstance(e, dict) or _encoded(e) != line:
            raise Reject("witness log: noncanonical line")
        ty = e.get("type")
        want = {"type", *CLOSE} if ty == "close" else {"type", *FIELDS.get(ty, ("?",))}
        if set(e) != want:
            raise Reject(f"witness log: fields {sorted(set(e) ^ want)} of a {ty} line")
        for k, v in e.items():
            if not _field_ok(k, v):
                raise Reject(f"witness log: field {k} of a {ty} line is not a {CLASS.get(k, 'known field')}")
        seen[ty] = seen.get(ty, 0) + 1
    return seen


def entries(log):
    """A log given as entries, or as the path or the bytes of a sealed file."""
    return read(log) if isinstance(log, (str, bytes, os.PathLike)) else list(log)


def state(log, upto=None):
    """The order rules over the log (its first upto entries): the plan first, once; the prover's genesis before any
    other prover message, once; commits for t = 1, 2, ... in order, each preceded by its announcements (t, 0), (t, 1),
    ..., (t, k-1), k >= 1, in that order, all logged after commit t-1 (k > 1: decode steps committed together);
    challenge ids 0, 1, ..., one open at a time, each reply or miss for the open challenge, each draw right after its
    reply; times never decreasing. Returns the plan, the chain values (index t), the layout commitment C_L of the
    genesis line (layout; None before it), the announcements {(t, j): S_{t,j}} and per challenge the witness's view (as
    view): T and the announced steps as logged before its reply."""
    E = entries(log)[:upto]
    if not E:
        raise Reject("witness log: empty")
    _entry(E[0])
    if E[0]["type"] != "plan":
        raise Reject("witness log: no plan first")
    chain, sched, chs, layout = [], {}, [], None
    T, k, op, last, sch = 0, 0, None, 0, 0               # k: announcements logged for commit T+1
    t_prev = 0                           # the latest challenge with a logged reply: its T
    for i, e in enumerate(E[1:], 1):
        _entry(e)
        ty = e["type"]
        if ty == "plan":
            raise Reject("witness log: a second plan")
        if e["t_ns"] < last:
            raise Reject("witness log: time goes backwards")
        last = e["t_ns"]
        if ty in PROVER:
            if (ty == "genesis") == bool(chain):
                raise Reject("witness log: the prover's genesis is not its first message, or comes twice")
        if ty == "genesis":
            chain.append(bytes.fromhex(e["R"]))
            layout = bytes.fromhex(e["L"])
        elif ty == "sched":
            if (e["t"], e["j"]) != (T + 1, k):
                raise Reject(f"announcement ({e['t']}, {e['j']}) out of order (next is ({T + 1}, {k}))")
            sched[(e["t"], e["j"])] = bytes.fromhex(e["S"])
            k += 1
        elif ty == "commit":
            if e["t"] != T + 1 or not k:
                raise Reject(f"commit {e['t']} out of order or not announced (last commit {T})")
            chain.append(bytes.fromhex(e["R"]))
            T, k = T + 1, 0
        elif ty == "nonce":
            if op is not None or e["cid"] != len(chs) or not sch <= e["scheduled_ns"] <= e["t_ns"]:
                raise Reject(f"witness log: nonce {e['cid']} (open challenge, id or schedule)")
            sch = e["scheduled_ns"]
            op = dict(cid=e["cid"], nonce=bytes.fromhex(e["nonce"]), scheduled_ns=sch, time_issue=e["t_ns"], T=None,
                      pending=None, S=None, genesis=None, t_prev=t_prev, reply=None,
                      time_reply=None, missed=False, nonce2=None)
            chs.append(op)
        elif ty in ("reply", "missed"):
            if op is None or e["cid"] != op["cid"]:
                raise Reject(f"witness log: {ty} for challenge {e['cid']}, which is not open")
            if ty == "reply":                  # the state is read at the reply (SPEC 8.1)
                op.update(reply=bytes.fromhex(e["reply"]), time_reply=e["t_ns"], T=T, pending=k,
                          S=[sched[(T + 1, j)] for j in range(k)], genesis=bool(chain))
                t_prev = op["T"]
            else:
                op["missed"] = True
            op = None
        elif ty == "draw":
            if not E[0]["m"]:
                raise Reject("witness log: a draw in a log whose plan has none (m = 0)")
            if E[i - 1]["type"] != "reply" or E[i - 1]["cid"] != e["cid"]:
                raise Reject(f"witness log: draw {e['cid']} not right after its reply")
            chs[e["cid"]]["nonce2"] = bytes.fromhex(e["nonce2"])
    return dict(plan=E[0], chain=chain, layout=layout, sched=sched, challenges=chs, T=T, pending=k, open=op)


def view(log, cid):
    """The witness's view of challenge cid, from the log up to its draw (a later violation does not touch it): T (the
    commits logged before the reply), pending (the announcements for commit T+1 logged before it; announced: pending
    >= 1) and S (their commitments, in order); entries logged between the nonce and the reply are ordinary entries
    and count. Also the reply (t, gate, kind, response root), nonce2, the response time (the reply's arrival minus the
    nonce's send time, on the witness's clock), t_prev (the latest earlier challenge with a logged reply: its T). T,
    pending and S are None without a reply."""
    E = entries(log)
    stop = ("draw", "missed") if E and isinstance(E[0], dict) and E[0].get("m") else ("reply", "missed")  # m = 0: no draw
    end = next((i for i, e in enumerate(E) if isinstance(e, dict) and e.get("type") in stop
                and e.get("cid") == cid), len(E) - 1)
    st = state(E, end + 1)
    if not 0 <= cid < len(st["challenges"]):
        raise Reject(f"witness log: no challenge {cid}")
    v = dict(st["challenges"][cid], kind=st["plan"]["kind"], m=st["plan"]["m"])
    if v["reply"] is not None:
        t, g = struct.unpack_from("<Qq", v["reply"])
        v.update(t=t, gate=None if g == W.NO_GATE else g, reply_kind=v["reply"][16:32], response=v["reply"][32:],
                 response_ms=(v["time_reply"] - v["time_issue"]) / 1e6)
    return v


def check_reply(v):
    """The reply rules (SPEC 8.1, amendment 3): a reply and, with m > 0, its draw are logged; the reply names the challenge's kind
    and states t = T, the commits logged before it (never a commit not yet logged). Nothing announced for T+1 before
    the reply (pending = 0): no gate. Announced (pending >= 1): a gate id or -1."""
    if v["missed"]:
        raise Reject(f"challenge {v['cid']} missed: no reply within reply_timeout_ns")
    if v["reply"] is None:
        raise Reject(f"challenge {v['cid']}: no reply logged")
    if v["m"] and v["nonce2"] is None:                    # m = 0 (SPEC 6.4): no draw
        raise Reject(f"challenge {v['cid']}: no draw logged after the reply")
    if not v["m"] and v["nonce2"] is not None:
        raise Reject(f"challenge {v['cid']}: a draw logged, but the plan has none (m = 0)")
    if not v["genesis"]:
        raise Reject(f"challenge {v['cid']}: reply before the prover's genesis")
    if v["reply_kind"] != v["kind"].encode().ljust(16, b"\0"):
        raise Reject(f"challenge {v['cid']}: the reply names another challenge kind")
    if v["t"] != v["T"]:
        raise Reject(f"challenge {v['cid']}: the reply states commit {v['t']}; the witness had logged {v['T']} "
                     f"before the reply")
    if not v["pending"] and v["gate"] is not None:
        raise Reject(f"challenge {v['cid']}: a gate stated, but no step was announced before the reply")
    if v["pending"] and (v["gate"] is None or v["gate"] < -1):
        raise Reject(f"challenge {v['cid']}: step {v['T'] + 1} announced before the reply, but no gate or -1")


def _record(v):
    """The challenge as verify.challenge_record takes it (verify.WITNESS_FIELDS); mt = 0: every commit is checked."""
    check_reply(v)
    T, k = v["T"], v["pending"]
    return dict(cid=v["cid"], nonce=v["nonce"], kind=v["kind"], m=v["m"], mt=0, t_issue=T, t_prev=v["t_prev"],
                pending=k, time_issue=v["time_issue"], t=v["t"], gate=v["gate"], response=v["response"],
                nonce2=v["nonce2"], time_reply=v["time_reply"], response_ms=v["response_ms"],
                inflight=T + 1 if k else None, sched=list(v["S"]))


def challenge_record(log, cid):
    """Challenge cid as the verifier uses it: the witness's view after the order and reply rules."""
    return _record(view(log, cid))


def log_view(log):
    """Everything the verifier takes from the witness's log (what Witness.log() returned): chain values,
    announcements, and per challenge its record; a challenge that breaks a reply rule, was missed or is open keeps
    only the fields of its nonce (verifying it then fails)."""
    st = state(log)
    out = []
    for c in st["challenges"]:
        v = dict(c, kind=st["plan"]["kind"], m=st["plan"]["m"])
        try:
            out.append(_record(view(log, c["cid"])) if c["reply"] is not None else _record(v))
        except Reject:
            out.append(dict(cid=c["cid"], nonce=c["nonce"], kind=v["kind"], m=v["m"], mt=0, time_issue=c["time_issue"]))
    return dict(chain=st["chain"], sched=st["sched"], challenges=out)


def read(path, receipt=None):
    """The sealed file (its path, or its bytes): canonical lines (witness.encoded), the close line last with the count
    of earlier lines and SHA-256 over them (the receipt; if given, it must equal it), nothing after it. Returns the
    entries before the close line; their fields and order are checked by state."""
    seal, out, closed = hashlib.sha256(), [], None
    for line in _lines(path):
        if closed is not None:
            raise Reject("witness log: data after the close line")
        try:
            item = json.loads(line)
        except (ValueError, RecursionError):              # RecursionError: nesting deeper than the parser's limit
            raise Reject("witness log: a line is not JSON") from None
        if not isinstance(item, dict) or _encoded(item) != line:
            raise Reject("witness log: noncanonical line")
        if item.get("type") == "close":
            if set(item) != {"type", "entries", "sha256"} or item["entries"] != len(out) or \
                    item["sha256"] != seal.hexdigest():
                raise Reject("witness log: seal")
            closed = item
            continue
        seal.update(line)
        out.append(item)
    if closed is None:
        raise Reject("witness log: not sealed")
    if receipt is not None and closed["sha256"] != receipt:
        raise Reject("witness log: not the file of this receipt")
    return out
