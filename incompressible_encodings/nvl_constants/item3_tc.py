"""Item 3: tensor cores. Dense square matrix multiplies through torch (cuBLAS / cuBLASLt): BF16 (torch.mm), FP8 E4M3
(torch._scaled_mm, BF16 output, per-tensor scales 1, with and without fast accumulation) and INT8 (torch._int_mm, INT32
output), n = 8192 and 16384, random normal data. Single launches after a 100 ms gap (15 rounds, interleaved) and back to
back for 3 s (first 1 s dropped), 2 rounds interleaved. Share of the advertised dense peak of the H100 NVL (NVIDIA
datasheet with-sparsity figures halved: BF16 1,671 -> 835.5 TFLOPS, FP8 and INT8 3,341 -> 1,670.5).

  python item3_tc.py [--quick]
"""
import sys
import time

import nvc

ADV = {"bf16": 835.5e12, "fp8": 1670.5e12, "fp8_fastacc": 1670.5e12, "int8": 1670.5e12}
GAP, EGAP, ROUNDS, CAP_S, CAP_ROUNDS = 0.1, 0.025, 15, 3.0, 2
if "--quick" in sys.argv:
    ROUNDS, CAP_S, CAP_ROUNDS = 3, 1.5, 1


def main():
    torch = nvc.start(__file__)
    S = nvc.Sampler(0.01)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    g = torch.Generator(device="cuda").manual_seed(5)
    vs = []
    for n in (8192, 16384):
        a16 = torch.randn(n, n, device="cuda", dtype=torch.bfloat16, generator=g)
        b16 = torch.randn(n, n, device="cuda", dtype=torch.bfloat16, generator=g)
        c16 = torch.empty(n, n, device="cuda", dtype=torch.bfloat16)
        a8 = (a16 * 0.5).to(torch.float8_e4m3fn)
        b8 = (b16 * 0.5).to(torch.float8_e4m3fn).t()             # column-major operand, as cuBLASLt FP8 wants
        one = torch.ones((), device="cuda", dtype=torch.float32)
        ai = torch.randint(-64, 64, (n, n), device="cuda", dtype=torch.int8, generator=g)
        bi = torch.randint(-64, 64, (n, n), device="cuda", dtype=torch.int8, generator=g).t()
        ci = torch.empty(n, n, device="cuda", dtype=torch.int32)
        flops = 2 * n ** 3
        mk = {
            "bf16": lambda a16=a16, b16=b16, c16=c16: torch.mm(a16, b16, out=c16),
            "fp8": lambda a8=a8, b8=b8, one=one: torch._scaled_mm(a8, b8, scale_a=one, scale_b=one, out_dtype=torch.bfloat16),
            "fp8_fastacc": lambda a8=a8, b8=b8, one=one: torch._scaled_mm(a8, b8, scale_a=one, scale_b=one,
                                                                          out_dtype=torch.bfloat16, use_fast_accum=True),
            "int8": lambda ai=ai, bi=bi, ci=ci: torch._int_mm(ai, bi, out=ci),
        }
        for dt, f in mk.items():
            f()
            torch.cuda.synchronize()
            ms = min(nvc.one(lambda _i, f=f: f(), 0.01)[0] for _ in range(3))
            vs.append(nvc.V(f"{dt}_{n}", (lambda cp, f=f: f()), flops, 0,
                            dict(item=3, dtype=dt, n=n, flop_per_launch=flops, advertised_dense=ADV[dt]), est_ms=ms))
            print(f"{dt:12s} n={n}: {ms:.3f} ms, {flops / ms / 1e9:.0f} TFLOPS (calibration)", flush=True)
    t0 = time.time()
    nvc.single_rounds(vs, ROUNDS, GAP)
    print(f"single rounds done in {time.time() - t0:.0f} s", flush=True)
    t0 = time.time()
    nvc.cap_rounds(vs, CAP_ROUNDS, CAP_S, S, warm_s=1.0, idle_s=0.0)
    print(f"cap rounds done in {time.time() - t0:.0f} s", flush=True)
    S.stop()
    rows = []
    for v in vs:
        r = nvc.summarize(v, sms)
        adv = v.info["advertised_dense"]
        r["single"]["pct_of_advertised"] = 100 * r["single"]["rate_per_s"]["median"] / adv
        r["cap"]["pct_of_advertised"] = 100 * r["cap"]["rate_per_s"]["median"] / adv
        mhz = [rd["nvml"].get("sm_mhz_median") for rd in r["cap"]["rounds"] if rd.get("nvml")]
        r["cap"]["nvml_sm_mhz_median_of_rounds"] = sorted(mhz)
        if mhz:
            f = sorted(mhz)[len(mhz) // 2]
            r["cap"]["flop_per_sm_per_clk_at_nvml_clock"] = r["cap"]["rate_per_s"]["median"] / (f * 1e6) / sms
        rows.append(r)
        nv = r["cap"]["rounds"][0]["nvml"]
        print(f"{v.key:18s} single {r['single']['rate_per_s']['median'] / 1e12:7.1f} T/s ({r['single']['pct_of_advertised']:5.1f}%)"
              f" | cap {r['cap']['rate_per_s']['median'] / 1e12:7.1f} T/s ({r['cap']['pct_of_advertised']:5.1f}%) "
              f"@ {nv.get('sm_mhz_median')} MHz, {nv.get('power_w_median', 0):.0f} W, cap flag {nv.get('sw_power_cap_frac')}",
              flush=True)
    nvc.write(f"item3_tc_{nvc.bus_label()}.json", dict(meta=nvc.meta(__file__, notes=dict(
        gap_s=GAP, rounds=ROUNDS, cap_s=CAP_S, cap_rounds=CAP_ROUNDS,
        advertised="H100 NVL datasheet, with-sparsity figures halved (BF16 1,671; FP8 / INT8 3,341 T/s), from memory, not re-checked online")),
        rows=rows))


if __name__ == "__main__":
    main()
