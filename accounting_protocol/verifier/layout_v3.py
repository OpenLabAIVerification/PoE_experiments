"""Accounting Protocol v3 — Layout, setup record, step-plan validation, and shared paused-image resolver."""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import blake3

from accounting_protocol.core import crypto_v3 as c3

DOM_SETUP = b"PoE/v3/setup\0"


def canonical_json(obj) -> bytes:
    """Canonical sorted-key compact JSON encoding used to hash worker profiles."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=bytes.hex).encode()


def profile_digest(profile: dict) -> bytes:
    """BLAKE3 digest of canonical JSON profile matching SetupRecord.profile_hash."""
    return blake3.blake3(canonical_json(profile)).digest()


@dataclass(frozen=True)
class ChallengedLayout:
    """Three challenged 2-MiB page regions [w | kv | pad] (SPEC §2)."""

    w_pages: int
    kv_pages: int
    pad_pages: int
    L: int
    n_slots: int
    slot_bytes: int
    G: int = 16

    def __post_init__(self) -> None:
        if self.w_pages < 0 or self.kv_pages <= 0 or self.pad_pages < 0:
            raise ValueError("invalid page counts")
        if self.npages <= 0 or self.npages % self.G != 0:
            raise ValueError(f"npages={self.npages} must be > 0 and divisible by G={self.G}")
        if self.L <= 0 or self.n_slots <= 0 or self.slot_bytes <= 0 or (self.slot_bytes % c3.CHUNK_BYTES) != 0:
            raise ValueError("invalid KV geometry")
        if self.L * self.n_slots * self.slot_bytes != self.kv_pages * c3.PAGE_BYTES:
            raise ValueError("L * n_slots * slot_bytes must equal kv_pages * 2 MiB")

    @property
    def npages(self) -> int:
        return self.w_pages + self.kv_pages + self.pad_pages

    @property
    def challenged_bytes(self) -> int:
        return self.npages * c3.PAGE_BYTES

    @property
    def w_chunks(self) -> int:
        return self.w_pages * c3.PAGE_CHUNKS

    @property
    def kv_chunks(self) -> int:
        return self.kv_pages * c3.PAGE_CHUNKS

    @property
    def pad_chunks(self) -> int:
        return self.pad_pages * c3.PAGE_CHUNKS

    @property
    def chunks_per_layer_slot(self) -> int:
        return self.slot_bytes // c3.CHUNK_BYTES

    @property
    def slot_total_chunks(self) -> int:
        return self.L * self.chunks_per_layer_slot

    def locate_chunk(self, page: int, chunk_in_page: int) -> Tuple[str, int]:
        """Map (page, chunk_in_page) -> (region in {'w','kv','pad'}, chunk_idx_in_region)."""
        if not (0 <= page < self.npages and 0 <= chunk_in_page < c3.PAGE_CHUNKS):
            raise ValueError(f"out-of-range chunk ({page}, {chunk_in_page})")
        if page < self.w_pages:
            return "w", page * c3.PAGE_CHUNKS + chunk_in_page
        kv_end = self.w_pages + self.kv_pages
        if page < kv_end:
            return "kv", (page - self.w_pages) * c3.PAGE_CHUNKS + chunk_in_page
        return "pad", (page - kv_end) * c3.PAGE_CHUNKS + chunk_in_page

    def kv_chunk_coords(self, kv_chunk_idx: int) -> Tuple[int, int, int]:
        """Map layer-major KV region chunk index -> (layer, slot, chunk_in_layer)."""
        cpl = self.chunks_per_layer_slot
        chunks_per_layer = self.n_slots * cpl
        layer = kv_chunk_idx // chunks_per_layer
        rem = kv_chunk_idx % chunks_per_layer
        slot = rem // cpl
        sub = rem % cpl
        return layer, slot, sub

    def kv_chunk_idx(self, layer: int, slot: int, chunk_in_layer: int) -> int:
        cpl = self.chunks_per_layer_slot
        return (layer * self.n_slots + slot) * cpl + chunk_in_layer

    def kv_slot_chunk_idx(self, layer: int, chunk_in_layer: int) -> int:
        return layer * self.chunks_per_layer_slot + chunk_in_layer

    def slice_page_range(self, g: int) -> Tuple[int, int]:
        npg = self.npages // self.G
        return g * npg, (g + 1) * npg

    def slice_has_kv(self, g: int) -> bool:
        lo, hi = self.slice_page_range(g)
        kv_lo, kv_hi = self.w_pages, self.w_pages + self.kv_pages
        return max(lo, kv_lo) < min(hi, kv_hi)


@dataclass(frozen=True)
class SetupRecord:
    """Immutable session setup record committed in genesis (SPEC §4.1, aligned-only V3)."""

    session_id: bytes
    role: str
    profile_hash: bytes
    layout: ChallengedLayout
    gpu_total_bytes: int
    profile_expected_remainder: int
    remainder_tolerance: int
    nlanes: int
    S: int
    C: int
    k_commit: bytes
    filler_seed: bytes
    w_root: bytes
    f_kv_root: bytes
    f_pad_root: bytes
    kv_encoding_tag: int = 0
    phase_order: str = "sequential"

    def __post_init__(self) -> None:
        for name, val in (
            ("session_id", self.session_id),
            ("profile_hash", self.profile_hash),
            ("k_commit", self.k_commit),
            ("filler_seed", self.filler_seed),
            ("w_root", self.w_root),
            ("f_kv_root", self.f_kv_root),
            ("f_pad_root", self.f_pad_root),
        ):
            if len(val) != 32:
                raise ValueError(f"{name} must be 32 bytes")
        if self.role not in ("prefill", "decode", "unified"):
            raise ValueError(f"invalid role {self.role!r}")
        if self.phase_order not in ("sequential",):
            raise ValueError(f"unknown phase_order {self.phase_order!r}")
        if self.nlanes <= 0 or self.S <= 0 or self.C <= 0 or (self.S % self.C) != 0:
            raise ValueError("invalid aligned challenge parameters")
        if self.gpu_total_bytes < self.layout.challenged_bytes:
            raise ValueError("challenged_bytes exceeds gpu_total_bytes")

    @property
    def f_root(self) -> bytes:
        return c3.parent_cv_unkeyed(self.f_kv_root, self.f_pad_root, root=True)

    @property
    def nck(self) -> int:
        return self.S // self.C

    @property
    def ck_bytes(self) -> int:
        return self.nlanes * self.nck * 16

    def setup_hash(self) -> bytes:
        role_b = self.role.encode("ascii")
        po_b = self.phase_order.encode("ascii")
        lay = self.layout
        buf = (
            DOM_SETUP
            + self.session_id
            + struct.pack("<I", len(role_b)) + role_b
            + self.profile_hash
            + struct.pack(
                "<IIIIIIIQQQIIII",
                lay.w_pages, lay.kv_pages, lay.pad_pages, lay.L, lay.n_slots, lay.slot_bytes, lay.G,
                self.gpu_total_bytes, self.profile_expected_remainder, self.remainder_tolerance,
                self.nlanes, self.S, self.C, self.kv_encoding_tag,
            )
            + struct.pack("<I", len(po_b)) + po_b
            + self.k_commit
            + self.filler_seed
            + self.w_root
            + self.f_kv_root
            + self.f_pad_root
        )
        return blake3.blake3(buf).digest()

    def check_account(self) -> Tuple[bool, int, int]:
        """Setup account check (SPEC §7): GPU_total - challenged <= expected_rem + tolerance."""
        unchallenged = self.gpu_total_bytes - self.layout.challenged_bytes
        limit = self.profile_expected_remainder + self.remainder_tolerance
        return (unchallenged <= limit), unchallenged, limit


@dataclass(frozen=True)
class StepPlan:
    reset_slots: Tuple[int, ...] = ()
    incoming_slots: Tuple[int, ...] = ()
    written_slots: Tuple[int, ...] = ()

    def commitment(self) -> bytes:
        return c3.announce_commitment(self.reset_slots, self.incoming_slots, self.written_slots)


@dataclass(frozen=True)
class ValidatedStepPlan:
    plan: StepPlan
    reset_pos: Dict[int, int]
    import_pos: Dict[int, int]
    write_pos: Dict[int, int]

    @property
    def n_reset(self) -> int:
        return len(self.plan.reset_slots)

    @property
    def n_import(self) -> int:
        return len(self.plan.incoming_slots)

    @property
    def n_write(self) -> int:
        return len(self.plan.written_slots)


def validate_step_plan(
    plan: StepPlan,
    expected_s_t: bytes,
    expected_n_write: int,
    n_slots: int,
) -> ValidatedStepPlan:
    """Validate pre-step plan S_{T+1} once per audited paused step (SPEC §6.2)."""
    if plan.commitment() != expected_s_t:
        raise ValueError("StepPlan commitment mismatch against witness-logged S_{T+1}")
    if len(plan.written_slots) != expected_n_write:
        raise ValueError(f"written_slots length {len(plan.written_slots)} != n_{{T+1}}={expected_n_write}")

    seen = set()
    reset_pos: Dict[int, int] = {}
    import_pos: Dict[int, int] = {}
    write_pos: Dict[int, int] = {}

    for label, seq, dest in (
        ("reset", plan.reset_slots, reset_pos),
        ("import", plan.incoming_slots, import_pos),
        ("write", plan.written_slots, write_pos),
    ):
        for idx, s in enumerate(seq):
            if not isinstance(s, int) or not (0 <= s < n_slots):
                raise ValueError(f"out-of-range {label} slot {s} (n_slots={n_slots})")
            if s in seen:
                raise ValueError(f"duplicate or overlapping slot {s} in {label} list")
            seen.add(s)
            dest[s] = idx

    return ValidatedStepPlan(plan=plan, reset_pos=reset_pos, import_pos=import_pos, write_pos=write_pos)


def validate_reachable_progress(
    l: int,
    r_done: int,
    i_done: int,
    n_reset: int,
    n_import: int,
    L: int,
    phase_order: str = "sequential",
) -> Tuple[bool, str]:
    """Check progress tuple (l, r_done, i_done) satisfies the profile's reachable phase order (SPEC §5.2)."""
    if l == c3.IDLE_LAYER_SENTINEL:
        if r_done != 0 or i_done != 0:
            return False, f"idle reply must have r_done=0, i_done=0; got ({r_done}, {i_done})"
        return True, "ok"
    if not (0 <= l <= L):
        return False, f"layer l={l} out of [0, {L}]"
    if not (0 <= r_done <= n_reset):
        return False, f"r_done={r_done} out of [0, {n_reset}]"
    if not (0 <= i_done <= n_import):
        return False, f"i_done={i_done} out of [0, {n_import}]"
    if phase_order == "sequential":
        if i_done > 0 and r_done != n_reset:
            return False, f"sequential phase violation: i_done={i_done} before resets finished ({r_done}/{n_reset})"
        if l > 0 and (r_done != n_reset or i_done != n_import):
            return False, (
                f"sequential phase violation: l={l} before reset/import finished "
                f"(r_done={r_done}/{n_reset}, i_done={i_done}/{n_import})"
            )
    else:
        return False, f"unknown phase_order {phase_order!r}"
    return True, "ok"


def resolve_kv_coordinate(
    slot: int,
    layer: int,
    l: int,
    r_done: int,
    i_done: int,
    validated_plan: Optional[ValidatedStepPlan],
    L: int,
) -> Tuple[str, Optional[int], Optional[int]]:
    """Shared paused-image KV resolver for Check 1 and Check 2 (SPEC §6.2).

    Returns (source, expected_origin, expected_ord):
      - source == "F_kv": deterministic filler (expected_origin=None, expected_ord=None)
      - source == "lam_T": slot resolved under prior committed ledger Λ_T (may be ZERO32 -> F_kv)
      - source == "lam_T1": slot resolved under pending step's closing ledger Λ_{T+1} with exact
        (expected_origin in {ORIGIN_LOCAL_FWD, ORIGIN_IMPORT}, expected_ord).
    """
    if not (0 <= layer < L):
        raise ValueError(f"layer {layer} out of [0, {L})")
    if l == c3.IDLE_LAYER_SENTINEL:
        if r_done != 0 or i_done != 0:
            raise ValueError("idle reply must have r_done=0, i_done=0")
        return "lam_T", None, None

    if validated_plan is None:
        raise ValueError("mid-step resolution requires a validated StepPlan S_{T+1}")

    r_idx = validated_plan.reset_pos.get(slot)
    if r_idx is not None and r_idx < r_done:
        return "F_kv", None, None

    i_idx = validated_plan.import_pos.get(slot)
    if i_idx is not None and i_idx < i_done:
        return "lam_T1", c3.ORIGIN_IMPORT, i_idx

    w_idx = validated_plan.write_pos.get(slot)
    if w_idx is not None and layer < l:
        return "lam_T1", c3.ORIGIN_LOCAL_FWD, w_idx

    return "lam_T", None, None
