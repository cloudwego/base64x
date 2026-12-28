# Formal Verification for Go 1.28 `simd/archsimd` Backend

This directory contains Z3 SMT and exhaustive state-machine verification scripts
for `base64x_simd_amd64.go`, `base64x_simd_arm64.go`, `base64x_simd_common.go`
(Go 1.28+ default-enabled `simd/archsimd`), and `base64x.go`, run automatically
in GitHub Actions (`.github/workflows/formal-verification.yml`).

## Scope & Guarantees

`prove_simd.py` reads `base64x_simd_amd64.go`, `base64x_simd_arm64.go`,
`base64x_simd_common.go`, and `base64x.go` directly from the current checkout
(logging SHA-256 and Z3 version) and verifies:

1. **Source-extracted tables, masks, multipliers & guards**: extracts alphabets,
   AVX2/AVX-512VBMI shuffle/permute tables (`avx2EncShuf4`, `avx2DecPack`,
   `avx2DecPerm`), encode/decode LUTs, bitmasks (`0x0FC0FC00`, `0x0000FC00`,
   `0x0FC00000`, `0x003F03F0`), shift/multiply constants (`0x0006000A`,
   `0x01000010`), all 4 byte coefficients of `madd1` (`0x01400140`) and `madd2`
   (`0x00011000`), AVX2 encode thresholds (`c51`/`c26`/`c13`), AVX2 special-byte
   deltas, `base64x.go` Raw `EncodedLen`/`DecodedLen` formulas, and safety guards.
2. **Full-vector 32B (AVX2) & 64B (AVX-512VBMI) encode/decode equivalence**:
   proves bit-level equivalence to RFC 4648 across all $2^{24}$ input triples
   (both AVX-512VBMI `ShiftRight`/`VPSRLVW` and AVX2 `mask0Lo>>10 | mask0Hi>>6`),
   all 64 6-bit symbols, all 256 byte values, 128-bit lane shuffles/permutes
   (`avx2DecPack` + `avx2DecPerm`), 64B `vbmiDecPack` mapping, and
   `DotProductPairsSaturated` non-saturation ($\max = 4095 < 32767$).
3. **Loop invariants, footprints & signed overflow**:
   verifies encode output-bounds derivation from API preconditions, invariant
   preservation (`si`/`di` steps), ranking-function progress, AVX2 `si - 4 >= 0`,
   stack `[64]byte` tail copy bounds, and signed 64-bit/32-bit `EncodedLen`/`DecodedLen`
   overflow freedom within documented domains.
4. **Byte-level JSON escape parser & scalar block FSM**:
   exhaustively checks the modeled `unescapeJSONChar` (`\r`, `\n`, `\/`,
   `\uXXXX`, truncated/invalid/non-ASCII escapes) and `decodeBlockScalar`
   padding rejection (`pad+nb != 4`) and emit bounds.
5. **Anti-vacuity & targeted source mutation tests (`test_mutations.py`)**:
   verifies lemma preconditions are satisfiable and confirms that 24 specific
   source mutations each trigger their expected verification failure (requiring
   exact `got sat, expected unsat` for Z3 counterexamples).
6. **Compiled assembly property gate & Z3 kernel lifter (`verify_asm.py`, `test_asm_mutations.py`)**:
   operates directly on Go 1.28+ compiled ELF64 test binaries (`GOARCH=amd64`
   and `GOARCH=arm64`) and their `go tool objdump` disassembly:
   - **Tier 1 (Property Gate)**: enforces AVX2 ISA purity (zero `ZMM`/`K`
     registers and zero AVX-512/EVEX mnemonics in `encodeAVX2`/`decodeAVX2`),
     zero heap allocations / `runtime.memmove` calls across all 6 SIMD
     functions, and mandatory hardware SIMD lowering & compiled loop strides.
   - **Tier 2 (Straight-Line Assembly → Z3 Lifter)**: reads constant tables
     directly from ELF `.rodata`/`.noptrdata` (and checks BSS `init()` symbol
     bindings via `.symtab`), tracks prologue register/spill constants for both
     Std and URL branches, and symbolically executes the actual compiled 1x
     SIMD instructions for all 6 kernels (`encodeAVX512VBMI`, `encodeAVX2`,
     `decodeAVX512VBMI`, `decodeAVX2`, `encodeNEON`, `decodeNEON`) in Z3
     BitVecs (18 proofs total), guarded by 11 targeted assembly mutation tests.

## Trusted Computing Base (TCB) & Dynamic Testing

`prove_simd.py` verifies source-extracted algorithms, constants, and loop
bounds; `verify_asm.py` removes Go compiler lowering of the 1x SIMD kernel
instructions from the TCB by lifting the actual compiled assembly into Z3.
Full-function control flow, ABI/stack frames, and runtime memory safety are
covered by dynamic regression tests (`base64x_guardpage_linux_amd64_test.go`
and `base64x_guardpage_linux_arm64_test.go` with `PROT_NONE` guard pages,
sentinel/in-place tests, and `go test -race`) in `.github/workflows/simd.yml`.

## Local Execution

```bash
pip install -r verification/requirements.txt
python3 verification/prove_simd.py
python3 verification/test_mutations.py
GOOS=linux GOARCH=amd64 go test -c -o /tmp/base64x_amd64.test .
GOOS=linux GOARCH=arm64 go test -c -o /tmp/base64x_arm64.test .
python3 verification/verify_asm.py --arch amd64 --binary /tmp/base64x_amd64.test
python3 verification/verify_asm.py --arch arm64 --binary /tmp/base64x_arm64.test
python3 verification/test_asm_mutations.py --arch amd64 --binary /tmp/base64x_amd64.test
python3 verification/test_asm_mutations.py --arch arm64 --binary /tmp/base64x_arm64.test
```
