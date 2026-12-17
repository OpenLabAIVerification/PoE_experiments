"""Small CPU oracle, non-contiguous overwrite and sparse reconstruction checks."""
import struct
import sys

import blake3
import numpy as np
import torch

import b3k
from filler import GEOMETRY, METHODS, REPO, Reset, SLOT_BYTES, commit, derive

sys.path.insert(0, str(REPO / "incompressible_encodings/demo/decoder"))
import reference  # noqa: E402  (the S2-64 CPU reference, Python integers)


def s2(cell):
    """S2-64 on each little-endian 64-bit word of a 64-byte cell."""
    words = struct.unpack("<8Q", cell)
    return struct.pack("<8Q", *(reference.encode_word(w, 0) for w in words))


def slot_ref(seed, method, slot, slots):
    """Compute one complete logical slot without any CUDA kernels or stored state."""
    _, level, passes, sloth = GEOMETRY[method]
    if not level:
        return b"".join(b3k.fill_ref(seed, b3k.TAG_KV, (layer*slots + slot)*2048, 2048)
                        for layer in range(64))

    def h(m, counter=0):
        return blake3.blake3(m, key=seed).digest(length=64, seek=counter*64)

    width = 1 << level
    output = bytearray()
    for start in range(slot*2048, (slot+1)*2048, width):
        x = [h(struct.pack("<I", start+i)) for i in range(width)]
        if sloth:
            x = [s2(c) for c in x]
        for stage in range(passes * level):
            bit = 1 << (stage % level)
            y = []
            for i in range(width):
                region = slice(32, 64) if i & bit else slice(0, 32)
                msg = x[i & ~bit][region] + x[i | bit][region]
                y.append(h(msg, ((stage+1) << 32) + start+i))
            x = y
        output.extend(b"".join(x))
    return bytes(output)


def main():
    slots = 5
    setup, coin = bytes(range(32)), bytes(reversed(range(32)))
    pool = torch.empty((64, slots, 2048), device="cuda", dtype=torch.uint8)
    selec = np.array([0, 2, slots-1], dtype="<i4")
    rng = np.random.default_rng(38)
    # Every line of every layer, non-multiple tail, repeated first and last.
    probes = np.r_[rng.permutation(pool.numel()//128), 0, pool.numel()//128-1, 0].astype("<i4")
    ids = torch.from_numpy(probes).cuda()
    response = torch.empty((len(ids), 128), dtype=torch.uint8, device="cuda")
    for method in METHODS:
        binding = commit(method, slots, setup)
        seed = derive(binding, coin)
        assert seed != derive(binding, setup)
        assert seed != derive(commit(method, slots-1, setup), coin)
        assert seed != derive(commit(method, slots, coin), coin)
        expected = np.frombuffer(b"".join(slot_ref(seed, method, i, slots)
                                           for i in range(slots)), "u1").reshape(slots, 64, 2048).transpose(1, 0, 2)
        r = Reset(pool, method, seed)
        saved = r.checkpoints()
        r.setup(saved)
        np.testing.assert_array_equal(pool.cpu().numpy(), expected)
        lines = expected.reshape(-1, 128)[probes]
        for op, ref in [(3, pool), (1, None), (2, saved)]:
            if op == 2 and saved is None:
                continue
            response.fill_(17)
            r.launch(op, ids, response, ref)
            np.testing.assert_array_equal(response.cpu().numpy(), lines)
        pool.fill_(23)
        r.reset(selec[:0])
        r.reset(selec)
        target = np.full_like(expected, 23)
        target[:, selec] = expected[:, selec]
        np.testing.assert_array_equal(pool.cpu().numpy(), target)
        for invalid in [[0, 0], [1, 0], [-1], [slots]]:
            try:
                r.reset(np.asarray(invalid, np.int32))
            except ValueError:
                continue
            raise AssertionError(invalid)
        print(method, "OK", blake3.blake3(expected.tobytes()).hexdigest())


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
