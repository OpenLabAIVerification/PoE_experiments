# Licence and sources

The study code uses the [Apache License 2.0](docs/kvhash-APACHE-2.0.txt). The documentation and results use [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Credit “Proof-of-Exhaustion experiments, NaciCankaya, AI Verification Observatory, https://github.com/ai-verification-observatory/PoE_experiments” and indicate changes.

Third-party code retains its own terms.

- `src/kvproof/kvhash_core.h` adapts [the Apache-2.0 KV hash implementation](https://github.com/NaciCankaya/hardware_rounding_error_zkp_poc/blob/1da0205/poc/b3gpu.py) for strided gathers, portable compression and a different tree reduction.
- The round and permutation follow Pearl Research Labs' CUDA BLAKE3 implementation under the [ISC licence](docs/kvhash-ISC.txt).
- The bundled portable BLAKE3 implementation includes its own `LICENSE_A2`, `LICENSE_A2LLVM` and `LICENSE_CC0` under `q32/standalone/vendor/blake3/` in the study and `vendor/blake3/` in the archive.
