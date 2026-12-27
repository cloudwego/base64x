# Formal Verification for Go 1.27 `simd/archsimd` Backend

This directory contains Z3 SMT and exhaustive state-machine verification scripts
for `base64x_simd_amd64.go`, run automatically in GitHub Actions
(`.github/workflows/formal-verification.yml`).

## Scope & Guarantees

`prove_go127_simd.py` reads `base64x_simd_amd64.go` directly from the current
checkout (logging its SHA-256 and Z3 version) and checks:

1. **Source-extracted constants (zero manual copies)**: extracts alphabets,
   AVX2/AVX-512VBMI shuffle/permute tables (`avx2EncShuf4`, `avx2DecPack`,
   `avx2DecPerm`, `vbmiEncShuf`, `vbmiDecPack`), encode/decode LUTs, bitmasks
   (`0x0FC0FC00`, `0x003F03F0`), multipliers (`0x04000040`, `0x01000010`,
   `0x01400140`, `0x00011000`), AVX2 special-byte deltas, and padding guards
   directly from Go source.
2. **Full-vector 32B (AVX2) & 64B (AVX-512VBMI) encode/decode equivalence**:
   proves bit-level equivalence to RFC 4648 across all $2^{24}$ input triples,
   all 64 6-bit symbols, all 256 byte values, 128-bit lane shuffles/permutes,
   and `DotProductPairsSaturated` non-saturation ($\max = 4095 < 32767$).
3. **Inductive loop invariants, termination & physical footprints**:
   verifies initialization, loop-invariant preservation, ranking-function
   strict progress, `si - 4 >= 0` for AVX2 overlapping loads, stack `[64]byte`
   copy safety for AVX-512 tails, and signed 64-bit/32-bit `EncodedLen`/`DecodedLen`
   overflow freedom within documented domains.
4. **Byte-level JSON escape parser & scalar block FSM**:
   exhaustively checks `unescapeJSONChar` (`\r`, `\n`, `\/`, `\uXXXX`,
   truncated/invalid/non-ASCII escapes) and `decodeBlockScalar` state transitions,
   padding rejection (`pad+nb != 4`), and per-write output bounds.
5. **Anti-vacuity & mutation tests (`test_mutations.py`)**:
   verifies lemma preconditions are satisfiable and confirms that corrupting
   tables, permutes, masks, or padding guards causes `prove_go127_simd.py` to fail.

## Trusted Computing Base (TCB)

These proofs verify the modeled Go algorithms, extracted constants, and bounds.
Runtime memory safety of compiler-lowered `simd/archsimd` machine code is
independently verified by `base64x_guardpage_linux_amd64_test.go` (`PROT_NONE`
guard pages) and `go test -race` in `.github/workflows/simd.yml`.

## Local Execution

```bash
pip install -r verification/requirements.txt
python3 verification/prove_go127_simd.py
python3 verification/test_mutations.py
```
