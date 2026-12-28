# Copyright 2026 CloudWeGo Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Targeted mutation test suite for verification/prove_simd.py.

Confirms that corrupting real tables, permutes, bitmasks, shifts, multipliers,
deltas, or safety guards in base64x_simd_amd64.go / base64x.go causes the
SPECIFIC expected verification obligation to fail (not an unrelated error/timeout).
"""

import contextlib
import io
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import prove_simd as proof  # noqa: E402


def run_mutations() -> None:
    src, sha, commit = proof.load_go_source()
    base64x_src = (proof.default_source_path().parent / "base64x.go").read_text(encoding="utf-8")
    arm64_src = (proof.default_source_path().parent / "base64x_simd_arm64.go").read_text(encoding="utf-8")

    # Baseline must pass.
    with contextlib.redirect_stdout(io.StringIO()):
        proof.verify_source(src, sha=sha, commit=commit, base64x_src=base64x_src, arm64_src=arm64_src)
    print("[OK] Baseline proof passes.")

    # (name, target_file, old, new, replace_all, expected_error_substring)
    mutations = [
        ("corrupt avx2DecPack both lanes", "simd", "2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -128,", "0, 1, 2, 6, 5, 4, 10, 9, 8, 14, 13, 12, -128,", True, "AVX2 full 32B decode pack+perm mismatch"),
        ("corrupt avx2DecPerm", "simd", "0, 1, 2, 4, 5, 6, 3, 7", "0, 1, 2, 3, 4, 5, 6, 7", False, "AVX2 full 32B decode pack+perm mismatch"),
        ("corrupt AVX-512 shift0 (Z3 sat)", "simd", "0x0006000A", "0x00060009", False, "AVX-512VBMI ShiftRight(VPSRLVW)+Mul unpack exact (all 2^24): got sat, expected unsat"),
        ("corrupt AVX2 mask0Lo (Z3 sat)", "simd", "0x0000FC00", "0x0000F800", False, "AVX2 (mask0Lo>>10 | mask0Hi>>6 | Mul) unpack exact (all 2^24): got sat, expected unsat"),
        ("corrupt decode madd1 low16 (Z3 sat)", "simd", "0x01400140", "0x01400141", True, "4x6->3B bit-packing exact (all 4 madd1 bytes): got sat, expected unsat"),
        ("corrupt decode madd1 high16 (Z3 sat)", "simd", "0x01400140", "0x01410140", True, "4x6->3B bit-packing exact (all 4 madd1 bytes): got sat, expected unsat"),
        ("corrupt AVX2 encode LUT (Z3 sat)", "simd", "71, 252, 252, 252,", "72, 252, 252, 252,", True, "AVX2 Encode LUT (Std) exact for all 64 symbols: got sat, expected unsat"),
        ("corrupt AVX2 special-byte delta (Z3 sat)", "simd", "uint8(0x2f), uint8(0xfd)", "uint8(0x2f), uint8(0xfe)", False, "AVX2 inverted-mask decode+validate (Std) exact: got sat, expected unsat"),
        ("corrupt vbmiDecPack table entry", "simd", "2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, 18, 17, 16, 22,", "2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, 18, 17, 16, 23,", False, "vbmiDecPack table mismatch"),
        ("corrupt VBMI LUT0Std sentinel 0x80->0x00 (Z3 sat)", "simd", "0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x3e,", "0x00, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x3e,", False, "AVX-512VBMI VPERMI2B decode+validate (Std) exact: got sat, expected unsat"),
        ("weaken encodeAVX512VBMI 4x guard 208->192 (Z3 sat)", "simd", "for si+208 <= n {", "for si+192 <= n {", False, "encodeAVX512VBMI 4x: source guard => physical load/store in-bounds & strict progress: got sat, expected unsat"),
        ("weaken decodeAVX512VBMI 4x out guard 208->192 (Z3 sat)", "simd", "for si+256 <= n && di+208 <= dn {", "for si+256 <= n && di+192 <= dn {", False, "decodeAVX512VBMI 4x: source guard => physical load/store in-bounds & strict progress: got sat, expected unsat"),
        ("corrupt unescapeJSONChar case 'r'", "simd", "return '\\r', pos + 1", "return '!', pos + 1", False, "Go unescapeJSONChar changed"),
        ("corrupt unescapeJSONChar ASCII bound", "simd", "if ok && v < 0x80 {", "if ok && v < 0x100 {", False, "Go unescapeJSONChar changed"),
        ("remove decodeBlockScalar JSON raw CR/LF guard", "simd", "if isJSON && (ch == '\\r' || ch == '\\n') {", "if false && (ch == '\\r' || ch == '\\n') {", False, "Go decodeBlockScalar changed"),
        ("remove short-padding guard", "simd", "if pad+nb != 4 {", "if false {", False, "Missing strict short-padding guard"),
        ("reintroduce unsafe LoadUint8x64Part", "simd", "copy(tmp[:48], src[si:si+48])", "_, _ = archsimd.LoadUint8x64Part(src[si:])", False, "Unsafe LoadUint8x64Part found"),
        ("regress Raw EncodedLen in base64x.go", "base64x", "return n/3*4 + (n%3*8+5)/6", "return (n*8 + 5) / 6", False, "Raw EncodedLen overflow-safe formula missing"),
        ("corrupt ARM64 NEON pMask0 (Z3 sat)", "arm64", "0x0000003F", "0x0000001F", False, "ARM64 NEON 4x6->3B shift+OR bit-packing exact (site #1/6): got sat, expected unsat"),
        ("corrupt ARM64 NEON ShiftAllLeft(18->17) site #1 (Z3 sat)", "arm64", "s0.And(pMask0).ShiftAllLeft(18)", "s0.And(pMask0).ShiftAllLeft(17)", False, "ARM64 NEON 4x6->3B shift+OR bit-packing exact (site #1/6): got sat, expected unsat"),
        ("corrupt ARM64 NEON ShiftAllLeft(18->17) 1x site #5 (Z3 sat)", "arm64", "r := s.And(pMask0).ShiftAllLeft(18)", "r := s.And(pMask0).ShiftAllLeft(17)", False, "ARM64 NEON 4x6->3B shift+OR bit-packing exact (site #5/6): got sat, expected unsat"),
        ("corrupt ARM64 NEON Std delta", "arm64", "uint8(0x2f), uint8(0xfd)", "uint8(0x2f), uint8(0xfe)", False, "NEON Std etVal/deltaVal diverged"),
        ("weaken ARM64 encodeNEON 4x guard 52->48 (Z3 sat)", "arm64", "for si+52 <= n {", "for si+48 <= n {", False, "encodeNEON 4x: source guard => physical 16B load/store in-bounds: got sat, expected unsat"),
        ("weaken ARM64 decodeNEON 1x guard 16->12 (Z3 sat)", "arm64", "for si+16 <= n && di+16 <= dn {", "for si+16 <= n && di+12 <= dn {", False, "decodeNEON 1x: source guard => physical 16B load/store in-bounds: got sat, expected unsat"),
    ]

    for name, target, old, new, replace_all, expected_substr in mutations:
        cur_simd, cur_b64, cur_arm64 = src, base64x_src, arm64_src
        if target == "simd":
            if old not in cur_simd:
                raise RuntimeError(f"Mutation target not found for {name}: {old!r}")
            cur_simd = cur_simd.replace(old, new) if replace_all else cur_simd.replace(old, new, 1)
        elif target == "arm64":
            if old not in cur_arm64:
                raise RuntimeError(f"Mutation target not found for {name}: {old!r}")
            cur_arm64 = cur_arm64.replace(old, new) if replace_all else cur_arm64.replace(old, new, 1)
        else:
            if old not in cur_b64:
                raise RuntimeError(f"Mutation target not found for {name}: {old!r}")
            cur_b64 = cur_b64.replace(old, new) if replace_all else cur_b64.replace(old, new, 1)

        try:
            with contextlib.redirect_stdout(io.StringIO()):
                proof.verify_source(cur_simd, sha="mutated", commit="mutated", base64x_src=cur_b64, arm64_src=cur_arm64)
        except RuntimeError as exc:
            if expected_substr not in str(exc):
                raise RuntimeError(f"Mutation {name!r} failed with unexpected error: {exc!r} (expected {expected_substr!r})") from exc
            print(f"[OK] Mutation caught ({name}): {exc}")
        else:
            raise RuntimeError(f"MUTATION ESCAPED! Proof unexpectedly passed for: {name}")

    print(f"\nALL {len(mutations)} TARGETED MUTATION TESTS CAUGHT.")


if __name__ == "__main__":
    run_mutations()
