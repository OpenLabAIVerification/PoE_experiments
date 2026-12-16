"""Retire a private update log chunk after independently reopening its base."""

import argparse
import json
from io import BytesIO

import numpy as np
from hbm32.analysis import desc
from hbm32.coverage import pad_hashes
from hbm32.image import PRIVATE, RESULTS, read
from hbm32.layer_clock import LayerLog
from hbm32.layer_service import announcement
from hbm32.online import append_log, load_log, request_stream
from hbm32.rolling import preservation, resume, serialize, sizes
from hbm32.state import Session, init_table, setup
from hbm32.witness import Record


def audit(name="extended", public=RESULTS, private=PRIVATE):
    folder, logs = public / name, private / name
    meta = read(folder / "metadata.json")
    width = meta["window"]
    run = read(folder / "record.json")
    evidence = run["evidence"]
    plan = read(logs / "plan.json")
    req = request_stream(**plan)
    blind = (logs / "blind.bin").read_bytes()
    image = meta["image"]
    claimed, _ = setup(meta["profile"], image, blind, req, width)
    layered = "layer_law" in image
    record = (LayerLog if layered else Record)(folder / "witness.jsonl")
    if (
        claimed != meta
        or evidence["receipt"] != record.digest
        or width != 128
        or evidence != read(folder / "replay.json")["evidence"]
        or len(record.cuts) != evidence["steps"] + 1
        or record.count != evidence["answers"]
    ):
        raise ValueError("unmatched experiment")
    initial = init_table(pad_hashes(private / "corpus.bin", blind, image["slots"], image["issuer"]))
    blob = serialize(Session(meta, blind, req, initial))
    directory = initial.nbytes
    del initial
    updates = load_log(logs / "updates.bin")
    batches = []
    pending = []
    delay = {d: [] for d in (0, 1, 2, 4, 8)}
    for start in range(0, evidence["steps"], width):
        state = resume(blob, meta, blind, req, start, record)
        end = min(start + width, evidence["steps"])
        journal = BytesIO()
        count = announced = 0
        old = (state.table["step"] > 0) & (state.table["step"] <= max(start - width, 0))
        for i in range(start + 1, end + 1):
            event, accepted, writes = next(updates)
            last = i == evidence["steps"]
            if last != record.cuts[i]["last"] or last != bool(not event["write"]):
                raise ValueError("unexpected last event")
            if layered and not last:
                digest, slots = announcement(state, {**event, "us": 0})
                if record.begins[i]["schedule"] != digest.hex() or slots != writes["slot"].tolist():
                    raise ValueError("schedule mismatch")
                announced += 1
            root, boundary = state.advance(event, accepted, writes, final=last)
            record.check(i, root, boundary)
            # Separate storage calculation. No expired slot or prompt
            # information is used by resume() or state.advance().
            if pending or i in record.receipts:
                indices = writes["slot"].tolist()
                for _, _, future in pending:
                    future.append(indices)
                pending.extend((indices, q.get("k", 64), []) for q in record.receipts.get(i, []))
                for current, k, future in pending:
                    for d, saved in delay.items():
                        if len(future) == d or (last and len(future) < d):
                            saved.append(preservation(current, k, future))
                pending = [t for t in pending if len(t[2]) < max(delay)]
            count += len(writes)
            append_log(journal, event, accepted, writes)
        before = len(blob)
        batches.append(
            dict(
                start=start,
                end=end,
                anchor=before,
                context_and_frame=before - directory,
                journal=journal.tell(),
                rows=count,
                announcements=announced,
                at_least_128_old_on_entry=int(np.count_nonzero(old)),
            )
        )
        journal.close()
        if end == evidence["steps"]:
            if (
                state.active
                or state.root.hex() != evidence["terminal"]
                or next(updates, None) is not None
            ):
                raise ValueError("incomplete terminal check")
        else:
            blob = serialize(state)
        del state
    total = (logs / "updates.bin").stat().st_size
    if (
        sum(b["journal"] for b in batches) != total
        or sum(b["rows"] for b in batches) != evidence["writes"]
        or any(len(values) != record.count for values in delay.values())
    ):
        raise ValueError("unmatched journal volume")
    return dict(
        name=name,
        receipt=record.digest,
        steps=evidence["steps"],
        period=width,
        n_windows=len(batches),
        restarts_after_setup=len(batches) - 1,
        directory_B=directory,
        full_updates_B=total,
        retention=sizes(batches),
        snapshot_bytes_by_additional_forwards={str(k): desc(v) for k, v in delay.items()},
        max_context_and_frame_B=max(b["context_and_frame"] for b in batches),
        max_journal_B=max(b["journal"] for b in batches),
        windows_with_older_rows=sum(b["at_least_128_old_on_entry"] > 0 for b in batches),
        announcements=sum(b["announcements"] for b in batches),
        windows=batches,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=("extended", "layers", "layers_pilot"))
    name = p.parse_args().name
    data = audit(name)
    (RESULTS / name / "retention.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    print({k: v for k, v in data.items() if k != "windows"})
