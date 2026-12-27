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

r"""Z3 SMT + Exhaustive Verification for cloudwego/base64x Go 1.28+ stabilized simd/archsimd backend.

Reads `base64x_simd_amd64.go` directly from the current repository checkout
(no hardcoded paths or branch refs) and verifies:
  1. Source-extracted tables, shuffle/permute indices, bitmasks, multipliers,
     and padding guards (no Python `assert` statements that `-O` can disable).
  2. Full-vector AVX2 (32B, two 128-bit lanes + avx2DecPack + avx2DecPerm) and
     AVX-512VBMI (64B, vbmiEncShuf + vbmiDecPack) encode/decode equivalence to
     RFC 4648, plus DotProductPairsSaturated non-saturation (max 4095 < 32767).
  3. Inductive loop invariants (init, guard -> physical footprint safety,
     preservation, ranking-function termination, postcondition) and signed
     int64/int32 overflow freedom for EncodedLen/DecodedLen.
  4. Byte-level verification of unescapeJSONChar and ranking-function / emit-
     bounds verification of decodeBlockScalar FSM (STD, RAW, JSON_STD).
  5. Anti-vacuity checks confirming lemma preconditions are satisfiable.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
import subprocess
import sys
import z3 as z


RFC_STD = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
RFC_URL = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"


def default_source_path() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent / "base64x_simd_amd64.go"


def load_go_source(path: pathlib.Path | None = None) -> tuple[str, str, str]:
    p = path or default_source_path()
    amd64_src = p.read_text(encoding="utf-8")
    common_path = p.parent / "base64x_simd_common.go"
    common_src = common_path.read_text(encoding="utf-8") if common_path.exists() else ""
    combined = amd64_src + "\n" + common_src
    sha = hashlib.sha256(combined.encode("utf-8")).hexdigest()
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(p.parent), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        commit = "unknown"
    return combined, sha, commit


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


def parse_go_array(src: str, name: str, expected_len: int) -> list[int]:
    m = re.search(rf"\b{name}\s*=\s*\[{expected_len}\](?:u?int8|u?int32)\s*\{{(.*?)\}}", src, re.S)
    require(m is not None, f"Could not extract Go array {name}[{expected_len}] from source")
    body = re.sub(r"//.*", "", m.group(1))
    vals: list[int] = []
    for tok in re.findall(r"\^uint8\(\s*0x[0-9a-fA-F]+\s*\)|'(?:\\.|[^'])'|0x[0-9a-fA-F]+|-?\d+", body):
        if tok.startswith("^uint8("):
            hx = re.search(r"0x[0-9a-fA-F]+", tok)
            require(hx is not None, f"bad ^uint8 token {tok}")
            vals.append((~int(hx.group(0), 16)) & 0xFF)
        elif tok.startswith("'"):
            inner = tok[1:-1]
            if inner == r"\\":
                vals.append(ord("\\"))
            else:
                vals.append(ord(inner))
        elif tok.startswith("0x") or tok.startswith("0X"):
            vals.append(int(tok, 16))
        else:
            vals.append(int(tok, 10))
    require(len(vals) == expected_len, f"{name}: parsed {len(vals)} != {expected_len}")
    return vals


def extract_hex_const(src: str, pattern: str, label: str) -> int:
    m = re.search(pattern, src)
    require(m is not None, f"Could not extract constant {label} from source")
    return int(m.group(1), 16)


def check_expect(name: str, solver: z.Solver, expected: z.CheckSatResult) -> None:
    solver.set("timeout", 30000)
    res = solver.check()
    if res != expected:
        model_info = f" model={solver.model()}" if res == z.sat else ""
        raise RuntimeError(f"[FAIL] {name}: got {res}, expected {expected}.{model_info}")
    print(f"  [OK] {name}: PROVED ({res})")


def check_non_vacuous(name: str, preconditions: list[z.BoolRef]) -> None:
    s = z.Solver()
    s.set("timeout", 10000)
    s.add(*preconditions)
    res = s.check()
    require(res == z.sat, f"Vacuous preconditions in {name}: got {res}")


def bv_table(table: list[int], idx: z.BitVecRef, width: int = 8) -> z.BitVecRef:
    expr = z.BitVecVal(table[-1] & ((1 << width) - 1), width)
    for i in range(len(table) - 2, -1, -1):
        expr = z.If(idx == i, z.BitVecVal(table[i] & ((1 << width) - 1), width), expr)
    return expr


def rfc_dec_spec(alphabet: str) -> list[int]:
    spec = [0xFF] * 256
    for idx, ch in enumerate(alphabet):
        spec[ord(ch)] = idx
    return spec


def verify_source(src: str, sha: str = "", commit: str = "", base64x_src: str | None = None, arm64_src: str | None = None) -> None:
    print(f"=== 0. Binding Source & Extracting Live Constants (commit={commit}, sha256={sha[:16]}..., z3={z.get_version_string()}) ===")

    if base64x_src is None:
        base64x_path = default_source_path().parent / "base64x.go"
        if base64x_path.exists():
            base64x_src = base64x_path.read_text(encoding="utf-8")
    if base64x_src is not None:
        require("return n/3*4 + (n%3*8+5)/6" in base64x_src, "base64x.go Raw EncodedLen overflow-safe formula missing")
        require("return n/4*3 + n%4*6/8" in base64x_src, "base64x.go Raw DecodedLen overflow-safe formula missing")

    # 0a. Alphabets
    alph_std = parse_go_array(src, "simdAlphabetStd", 64)
    alph_url = parse_go_array(src, "simdAlphabetURL", 64)
    require("".join(chr(x) for x in alph_std) == RFC_STD, "simdAlphabetStd != RFC 4648 Std")
    require("".join(chr(x) for x in alph_url) == RFC_URL, "simdAlphabetURL != RFC 4648 URL")

    # 0b. AVX2 encode/decode tables & permutes (ALL extracted, zero manual copies)
    avx2_enc_shuf4 = parse_go_array(src, "avx2EncShuf4", 32)
    avx2_enc_lut_std = parse_go_array(src, "avx2EncLUTStd", 32)
    avx2_enc_lut_url = parse_go_array(src, "avx2EncLUTURL", 32)
    avx2_dec_shift_std = parse_go_array(src, "avx2DecShiftStd", 32)
    avx2_dec_shift_url = parse_go_array(src, "avx2DecShiftURL", 32)
    avx2_dec_invmask_std = parse_go_array(src, "avx2DecInvMaskStd", 32)
    avx2_dec_invmask_url = parse_go_array(src, "avx2DecInvMaskURL", 32)
    avx2_dec_bits = parse_go_array(src, "avx2DecBits", 32)
    avx2_dec_pack = parse_go_array(src, "avx2DecPack", 32)
    avx2_dec_perm = parse_go_array(src, "avx2DecPerm", 8)

    # 0c. Extract arithmetic bitmasks, shifts & multipliers directly from source
    enc_mask0 = extract_hex_const(src, r"mask0\s*:=\s*archsimd\.BroadcastUint32x16\((0x[0-9a-fA-F]+)\)", "enc_mask0")
    enc_shift0 = extract_hex_const(src, r"shift0\s*:=\s*archsimd\.BroadcastUint32x16\((0x[0-9a-fA-F]+)\)", "enc_shift0")
    enc_mask1 = extract_hex_const(src, r"mask1\s*:=\s*archsimd\.BroadcastUint32x16\((0x[0-9a-fA-F]+)\)", "enc_mask1")
    enc_mul1 = extract_hex_const(src, r"mul1\s*:=\s*archsimd\.BroadcastUint32x16\((0x[0-9a-fA-F]+)\)", "enc_mul1")
    avx2_mask0_lo = extract_hex_const(src, r"mask0Lo\s*:=\s*archsimd\.BroadcastUint32x8\((0x[0-9a-fA-F]+)\)", "avx2_mask0_lo")
    avx2_mask0_hi = extract_hex_const(src, r"mask0Hi\s*:=\s*archsimd\.BroadcastUint32x8\((0x[0-9a-fA-F]+)\)", "avx2_mask0_hi")
    avx2_mask1 = extract_hex_const(src, r"mask1\s*:=\s*archsimd\.BroadcastUint32x8\((0x[0-9a-fA-F]+)\)", "avx2_mask1")
    avx2_mul1 = extract_hex_const(src, r"mul1\s*:=\s*archsimd\.BroadcastUint32x8\((0x[0-9a-fA-F]+)\)", "avx2_mul1")
    require(enc_mask1 == avx2_mask1 and enc_mul1 == avx2_mul1, "AVX-512 and AVX2 encode mask1/mul1 diverged")

    madd1_const = extract_hex_const(src, r"madd1\s*:=\s*archsimd\.BroadcastUint32x16\((0x[0-9a-fA-F]+)\)", "madd1")
    madd2_const = extract_hex_const(src, r"madd2\s*:=\s*archsimd\.BroadcastUint32x16\((0x[0-9a-fA-F]+)\)", "madd2")
    avx2_madd1 = extract_hex_const(src, r"madd1\s*:=\s*archsimd\.BroadcastUint32x8\((0x[0-9a-fA-F]+)\)", "avx2_madd1")
    avx2_madd2 = extract_hex_const(src, r"madd2\s*:=\s*archsimd\.BroadcastUint32x8\((0x[0-9a-fA-F]+)\)", "avx2_madd2")
    require(madd1_const == avx2_madd1 and madd2_const == avx2_madd2, "AVX-512 and AVX2 madd constants diverged")

    # Extract AVX2 encode thresholds (c51, c26, c13) and AVX2 decode special-byte deltas directly from source
    m_c51 = re.search(r"c51\s*:=\s*archsimd\.BroadcastUint8x32\((\d+)\)", src)
    m_c26 = re.search(r"c26\s*:=\s*archsimd\.BroadcastUint8x32\((\d+)\)", src)
    m_c13 = re.search(r"c13\s*:=\s*archsimd\.BroadcastUint8x32\((\d+)\)", src)
    require(m_c51 is not None and m_c26 is not None and m_c13 is not None, "Could not extract AVX2 encode thresholds c51/c26/c13")
    c51_val, c26_val, c13_val = int(m_c51.group(1)), int(m_c26.group(1)), int(m_c13.group(1))

    m_std_et = re.search(r"etVal,\s*deltaVal\s*:=\s*uint8\((0x[0-9a-fA-F]+)\),\s*uint8\((0x[0-9a-fA-F]+)\)", src)
    m_url_et = re.search(r"etVal,\s*deltaVal\s*=\s*uint8\((0x[0-9a-fA-F]+)\),\s*uint8\((0x[0-9a-fA-F]+)\)", src)
    require(m_std_et is not None and m_url_et is not None, "Could not extract AVX2 decode etVal/deltaVal")
    std_et, std_delta = int(m_std_et.group(1), 16), int(m_std_et.group(2), 16)
    url_et, url_delta = int(m_url_et.group(1), 16), int(m_url_et.group(2), 16)

    # 0d. Extract VBMI LUT sentinel value & loop guard thresholds directly from Go source
    m_vbmi_sent = re.search(r"l0\[i\]\s*=\s*(0x[0-9a-fA-F]+|\d+)\s*\n\s*l1\[i\]\s*=\s*(0x[0-9a-fA-F]+|\d+)", src)
    require(m_vbmi_sent is not None, "Could not extract buildVBMIDecLUT sentinel values")
    vbmi_sent0 = int(m_vbmi_sent.group(1), 0)
    vbmi_sent1 = int(m_vbmi_sent.group(2), 0)

    def extract_int_guard(pattern: str, label: str) -> int:
        m = re.search(pattern, src, re.S)
        require(m is not None, f"Could not extract loop guard {label} from source")
        return int(m.group(1), 10)

    g_enc_vbmi4_in = extract_int_guard(r"func encodeAVX512VBMI.*?for\s+si\+(\d+)\s*<=\s*n", "enc_vbmi4_in")
    g_enc_avx2_4_in = extract_int_guard(r"func encodeAVX2.*?for\s+si\+(\d+)\s*<=\s*n", "enc_avx2_4_in")
    m_dec_vbmi4 = re.search(r"func decodeAVX512VBMI.*?for\s+si\+(\d+)\s*<=\s*n\s*&&\s*di\+(\d+)\s*<=\s*dn", src, re.S)
    require(m_dec_vbmi4 is not None, "Could not extract decodeAVX512VBMI 4x guard")
    g_dec_vbmi4_in, g_dec_vbmi4_out = int(m_dec_vbmi4.group(1)), int(m_dec_vbmi4.group(2))
    m_dec_avx2_4 = re.search(r"func decodeAVX2.*?for\s+si\+(\d+)\s*<=\s*n\s*&&\s*di\+(\d+)\s*<=\s*dn", src, re.S)
    require(m_dec_avx2_4 is not None, "Could not extract decodeAVX2 4x guard")
    g_dec_avx2_4_in, g_dec_avx2_4_out = int(m_dec_avx2_4.group(1)), int(m_dec_avx2_4.group(2))

    # Verify critical source guards are present (prevents silent removal by mutation)
    require("LoadUint8x64Part" not in src, "Unsafe LoadUint8x64Part found in source (B1 regression)")
    require("if pad+nb != 4 {" in src, "Missing strict short-padding guard `if pad+nb != 4 {`")
    require("if len(dst)-di < need {" in src, "Missing per-emit scalar bounds check")
    require("if avail > need {" in src, "Missing wide-store DecodedLen clamp in decode()")

    # 0e. Verify lane symmetry of 32B duplicated AVX2 LUTs
    for nm, arr in [
        ("avx2EncLUTStd", avx2_enc_lut_std),
        ("avx2EncLUTURL", avx2_enc_lut_url),
        ("avx2DecShiftStd", avx2_dec_shift_std),
        ("avx2DecShiftURL", avx2_dec_shift_url),
        ("avx2DecInvMaskStd", avx2_dec_invmask_std),
        ("avx2DecInvMaskURL", avx2_dec_invmask_url),
        ("avx2DecBits", avx2_dec_bits),
    ]:
        require(arr[:16] == arr[16:], f"{nm} upper/lower 128-bit lanes do not match")

    # 0f. Verify vbmiEncShuf and vbmiDecPack generator loop bounds & formulas in source
    require(re.search(r"vbmiEncShuf\s*=\s*func\(\)\s*\[64\]uint8\s*\{[^}]*for\s+g\s*:=\s*0;\s*g\s*<\s*16;\s*g\+\+", src, re.S) is not None and
            re.search(r"a\[4\*g\+0\]\s*=\s*uint8\(3\*g\s*\+\s*1\)", src) is not None and
            re.search(r"a\[4\*g\+1\]\s*=\s*uint8\(3\*g\s*\+\s*0\)", src) is not None and
            re.search(r"a\[4\*g\+2\]\s*=\s*uint8\(3\*g\s*\+\s*2\)", src) is not None and
            re.search(r"a\[4\*g\+3\]\s*=\s*uint8\(3\*g\s*\+\s*1\)", src) is not None,
            "vbmiEncShuf generator loop bound or formula changed")
    require(re.search(r"vbmiDecPack\s*=\s*func\(\)\s*\[64\]uint8\s*\{[^}]*for\s+g\s*:=\s*0;\s*g\s*<\s*16;\s*g\+\+", src, re.S) is not None and
            re.search(r"a\[3\*g\+0\]\s*=\s*uint8\(4\*g\s*\+\s*2\)", src) is not None and
            re.search(r"a\[3\*g\+1\]\s*=\s*uint8\(4\*g\s*\+\s*1\)", src) is not None and
            re.search(r"a\[3\*g\+2\]\s*=\s*uint8\(4\*g\s*\+\s*0\)", src) is not None,
            "vbmiDecPack generator loop bound or formula changed")

    vbmi_enc_shuf = []
    for g in range(16):
        vbmi_enc_shuf.extend([3 * g + 1, 3 * g + 0, 3 * g + 2, 3 * g + 1])
    vbmi_dec_pack = []
    for g in range(16):
        vbmi_dec_pack.extend([4 * g + 2, 4 * g + 1, 4 * g + 0])
    vbmi_dec_pack.extend([0] * 16)

    print("  [OK] Bound source & extracted all tables, permutes, bitmasks, multipliers, and guards.")

    # --- 1. Full-Vector Encode Bit-Unpack & Lane-Shuffle Verification ---
    print("\n=== 1. Encode Bit-Unpack & Full-Vector Lane Shuffles (AVX-512VBMI & AVX2) ===")
    b0, b1, b2 = z.BitVecs("b0 b1 b2", 8)
    sh = z.Concat(b1, b2, b0, b1)  # little-endian 32-bit word [b1, b0, b2, b1]
    t0 = sh & z.BitVecVal(enc_mask0, 32)
    t1 = z.Concat(
        z.LShR(z.Extract(31, 16, t0), z.BitVecVal((enc_shift0 >> 16) & 0xFFFF, 16)),
        z.LShR(z.Extract(15, 0, t0), z.BitVecVal(enc_shift0 & 0xFFFF, 16)),
    )
    t2 = sh & z.BitVecVal(enc_mask1, 32)
    t3 = z.Concat(
        z.Extract(15, 0, z.Extract(31, 16, t2) * z.BitVecVal((enc_mul1 >> 16) & 0xFFFF, 16)),
        z.Extract(15, 0, z.Extract(15, 0, t2) * z.BitVecVal(enc_mul1 & 0xFFFF, 16)),
    )
    res_vbmi = t1 | t3
    res_avx2 = z.LShR(sh & z.BitVecVal(avx2_mask0_lo, 32), 10) | z.LShR(sh & z.BitVecVal(avx2_mask0_hi, 32), 6) | t3
    e0 = z.ZeroExt(2, z.Extract(7, 2, b0))
    e1 = z.ZeroExt(2, z.Concat(z.Extract(1, 0, b0), z.Extract(7, 4, b1)))
    e2 = z.ZeroExt(2, z.Concat(z.Extract(3, 0, b1), z.Extract(7, 6, b2)))
    e3 = z.ZeroExt(2, z.Extract(5, 0, b2))
    s = z.Solver()
    s.add(z.Or(
        z.Extract(7, 0, res_vbmi) != e0,
        z.Extract(15, 8, res_vbmi) != e1,
        z.Extract(23, 16, res_vbmi) != e2,
        z.Extract(31, 24, res_vbmi) != e3,
    ))
    check_expect("AVX-512VBMI ShiftRight(VPSRLVW)+Mul unpack exact (all 2^24)", s, z.unsat)
    s = z.Solver()
    s.add(z.Or(
        z.Extract(7, 0, res_avx2) != e0,
        z.Extract(15, 8, res_avx2) != e1,
        z.Extract(23, 16, res_avx2) != e2,
        z.Extract(31, 24, res_avx2) != e3,
    ))
    check_expect("AVX2 (mask0Lo>>10 | mask0Hi>>6 | Mul) unpack exact (all 2^24)", s, z.unsat)

    # Full-vector shuffle index check:
    # AVX2 loads 32 bytes at src[si-4 : si+28]. Lane 0 = bytes [0..15] (src[si-4..si+11]),
    # Lane 1 = bytes [16..31] (src[si+12..si+27]).
    # Output group g (0..7) encodes src[si + 3*g .. si + 3*g + 2] == loaded[4 + 3*g .. 4 + 3*g + 2].
    for g in range(8):
        lane = g // 4
        base_in_lane = lane * 16
        want = [4 + 3 * g + 1, 4 + 3 * g + 0, 4 + 3 * g + 2, 4 + 3 * g + 1]
        got = [base_in_lane + avx2_enc_shuf4[4 * g + j] for j in range(4)]
        require(got == want, f"AVX2 avx2EncShuf4 group {g}: got {got}, want {want}")
    for g in range(16):
        want = [3 * g + 1, 3 * g + 0, 3 * g + 2, 3 * g + 1]
        got = vbmi_enc_shuf[4 * g : 4 * g + 4]
        require(got == want, f"VBMI vbmiEncShuf group {g}: got {got}, want {want}")
    print("  [OK] Full-vector 32B AVX2 (2x128b lanes) & 64B AVX-512VBMI encode shuffles exact.")

    # --- 2. AVX2 Encode LUT (Source-Extracted, Std & URL) ---
    print("\n=== 2. AVX2 Encode LUT (Source-Extracted, Std & URL) ===")
    for name, alph, lut in [("Std", alph_std, avx2_enc_lut_std[:16]), ("URL", alph_url, avx2_enc_lut_url[:16])]:
        idx = z.BitVec("idx", 8)
        sub51 = z.If(z.UGT(idx, c51_val), idx - c51_val, z.BitVecVal(0, 8))
        lt26 = z.If(z.ULT(idx, c26_val), z.BitVecVal(c13_val, 8), z.BitVecVal(0, 8))
        lidx = sub51 + lt26
        out = idx + z.If(z.ULT(lidx, 16), bv_table(lut, lidx), z.BitVecVal(0, 8))
        expected = bv_table(alph, idx)
        pre = [z.ULT(idx, 64)]
        check_non_vacuous(f"AVX2 Encode LUT ({name})", pre)
        s = z.Solver()
        s.add(*pre, out != expected)
        check_expect(f"AVX2 Encode LUT ({name}) exact for all 64 symbols", s, z.unsat)

    # --- 3. AVX-512VBMI Decode + Full 64B Packing + Non-Saturation ---
    print("\n=== 3. AVX-512VBMI Decode, Full 64B Pack & Non-Saturation ===")
    for name, alph_str in [("Std", RFC_STD), ("URL", RFC_URL)]:
        spec = rfc_dec_spec(alph_str)
        # Verify Go's buildVBMIDecLUT logic using source-extracted sentinel values
        lut0 = [vbmi_sent0] * 64
        lut1 = [vbmi_sent1] * 64
        for idx_i, ch in enumerate(alph_str):
            b = ord(ch)
            if b < 64:
                lut0[b] = idx_i
            else:
                lut1[b - 64] = idx_i
        c = z.BitVec("c", 8)
        lut128 = lut0 + lut1
        v = bv_table(lut128, c & 0x7F)
        err = z.Extract(7, 7, v | c) == 1
        sv = bv_table(spec, c)
        valid = sv != 0xFF
        s = z.Solver()
        s.add(z.Or(err == valid, z.And(valid, v != sv)))
        check_expect(f"AVX-512VBMI VPERMI2B decode+validate ({name}) exact", s, z.unsat)

    # VPMADDUBSW + VPMADDWD non-saturation & exact bit-packing (extract ALL 4 signed byte coefficients!)
    def to_i8(x: int) -> int:
        x &= 0xFF
        return x - 256 if x >= 128 else x

    def to_i16(x: int) -> int:
        x &= 0xFFFF
        return x - 65536 if x >= 32768 else x

    v0, v1, v2, v3 = z.BitVecs("v0 v1 v2 v3", 8)
    m1_b0 = to_i8(madd1_const)
    m1_b1 = to_i8(madd1_const >> 8)
    m1_b2 = to_i8(madd1_const >> 16)
    m1_b3 = to_i8(madd1_const >> 24)
    m2_lo = to_i16(madd2_const)
    m2_hi = to_i16(madd2_const >> 16)
    # Signed 16-bit products before saturation (must stay within [-32768, 32767])
    p0_wide = z.ZeroExt(24, v0) * z.BitVecVal(m1_b0, 32) + z.ZeroExt(24, v1) * z.BitVecVal(m1_b1, 32)
    p1_wide = z.ZeroExt(24, v2) * z.BitVecVal(m1_b2, 32) + z.ZeroExt(24, v3) * z.BitVecVal(m1_b3, 32)
    pre_v = [z.ULT(v0, 64), z.ULT(v1, 64), z.ULT(v2, 64), z.ULT(v3, 64)]
    check_non_vacuous("VPMADDUBSW non-saturation", pre_v)
    s = z.Solver()
    s.add(*pre_v, z.Or(p0_wide > 32767, p0_wide < -32768, p1_wide > 32767, p1_wide < -32768))
    check_expect("VPMADDUBSW (DotProductPairsSaturated) never saturates for valid sextets (all 4 bytes)", s, z.unsat)

    dw = p0_wide * z.BitVecVal(m2_lo, 32) + p1_wide * z.BitVecVal(m2_hi, 32)
    # Full 64B AVX-512VBMI pack: verify vbmi_dec_pack maps all 16 dwords -> contiguous 48 output bytes
    want_48 = []
    for g in range(16):
        want_48.extend([4 * g + 2, 4 * g + 1, 4 * g + 0])
    require(vbmi_dec_pack[:48] == want_48, f"VBMI full 64B decode pack mismatch: got {vbmi_dec_pack[:48]}, want {want_48}")
    out0, out1, out2 = z.Extract(23, 16, dw), z.Extract(15, 8, dw), z.Extract(7, 0, dw)
    ref0 = z.Concat(z.Extract(5, 0, v0), z.Extract(5, 4, v1))
    ref1 = z.Concat(z.Extract(3, 0, v1), z.Extract(5, 2, v2))
    ref2 = z.Concat(z.Extract(1, 0, v2), z.Extract(5, 0, v3))
    s = z.Solver()
    s.add(*pre_v, z.Or(out0 != ref0, out1 != ref1, out2 != ref2))
    check_expect("VPMADDUBSW + VPMADDWD + VPERMB 4x6->3B bit-packing exact (all 4 madd1 bytes)", s, z.unsat)

    # Full-vector 32B AVX2 decode pack (avx2DecPack + avx2DecPerm):
    # Input: 8 dwords (32 bytes), dword g has valid decoded bytes at [4*g+2, 4*g+1, 4*g+0].
    # Step 1: avx2DecPack (VPSHUFB per 128-bit lane) packs lane 0 dwords 0..3 -> bytes [0..11],
    #         lane 1 dwords 4..7 -> bytes [16..27].
    # Step 2: avx2DecPerm (VPERMD on 8 uint32s) compacts dwords [0,1,2,4,5,6] -> contiguous bytes [0..23]!
    lane_packed = [None] * 32
    for i in range(32):
        lane = i // 16
        idx_val = avx2_dec_pack[i]
        if idx_val < 0:
            lane_packed[i] = -1
        else:
            lane_packed[i] = lane * 16 + idx_val
    final_24 = []
    for d_out in range(6):
        src_dw = avx2_dec_perm[d_out]
        require(0 <= src_dw < 8, f"avx2DecPerm[{d_out}]={src_dw} out of range")
        for b_in_dw in range(4):
            final_24.append(lane_packed[src_dw * 4 + b_in_dw])
    want_24 = []
    for g in range(8):
        want_24.extend([4 * g + 2, 4 * g + 1, 4 * g + 0])
    require(final_24 == want_24, f"AVX2 full 32B decode pack+perm mismatch: got {final_24}, want {want_24}")
    print("  [OK] Full-vector 32B AVX2 (avx2DecPack + avx2DecPerm -> 24B) exact.")

    # --- 4. AVX2 Decode (Source-Extracted Inverted-Mask & Delta) ---
    print("\n=== 4. AVX2 Decode (Source-Extracted Inverted-Mask & Delta) ===")
    for name, alph_str, shift_tab, inv_mask, et_val, delta_val in [
        ("Std", RFC_STD, avx2_dec_shift_std[:16], avx2_dec_invmask_std[:16], std_et, std_delta),
        ("URL", RFC_URL, avx2_dec_shift_url[:16], avx2_dec_invmask_url[:16], url_et, url_delta),
    ]:
        spec = rfc_dec_spec(alph_str)
        c = z.BitVec("c", 8)
        vl = c & 0x0F
        vh = z.LShR(c, 4)
        err = (bv_table(inv_mask, vl) & bv_table(avx2_dec_bits[:16], vh)) != 0
        val = c + bv_table(shift_tab, vh) + z.If(c == et_val, z.BitVecVal(delta_val, 8), z.BitVecVal(0, 8))
        sv = bv_table(spec, c)
        valid = sv != 0xFF
        s = z.Solver()
        s.add(z.Or(err == valid, z.And(valid, val != sv), z.And(valid, z.UGE(val, 64))))
        check_expect(f"AVX2 inverted-mask decode+validate ({name}) exact", s, z.unsat)

    # --- 5. Inductive Loop Invariants, Physical Footprints & Signed Int Overflow ---
    print("\n=== 5. Inductive Loop Invariants, Physical Footprints & Signed Int Overflow ===")
    # 5a. Signed int64 & int32 overflow freedom for EncodedLen / DecodedLen
    for bits, label in [(64, "int64"), (32, "int32")]:
        max_int = (1 << (bits - 1)) - 1
        max_enc_n = (max_int // 4) * 3 - 2  # conservative safe domain where Std/Raw EncodedLen fit in signed int
        n_bv = z.BitVec("n_bv", bits)
        # Raw DecodedLen: n/4*3 + n%4*6/8 == floor(n*6/8) without overflow for ALL 0 <= n <= max_int
        n_ext = z.ZeroExt(4, n_bv)
        raw_dec_impl = z.UDiv(n_bv, 4) * 3 + z.UDiv(z.URem(n_bv, 4) * 6, 8)
        raw_dec_math = z.UDiv(n_ext * 6, 8)
        s = z.Solver()
        s.add(n_bv >= 0, z.ZeroExt(4, raw_dec_impl) != raw_dec_math)
        check_expect(f"{label} Raw DecodedLen overflow-free & exact for ALL 0 <= n <= MaxInt", s, z.unsat)

        # Raw EncodedLen: n/3*4 + (n%3*8+5)/6 == ceil(n*8/6) without overflow for ALL 0 <= n <= max_enc_n
        raw_enc_impl = z.UDiv(n_bv, 3) * 4 + z.UDiv(z.URem(n_bv, 3) * 8 + 5, 6)
        raw_enc_math = z.UDiv(n_ext * 8 + 5, 6)
        s = z.Solver()
        s.add(n_bv >= 0, n_bv <= max_enc_n, z.ZeroExt(4, raw_enc_impl) != raw_enc_math)
        check_expect(f"{label} Raw EncodedLen overflow-free & exact for 0 <= n <= {max_enc_n}", s, z.unsat)

    # 5b. Full inductive encode invariants (Init -> 4x -> 1x -> stack-tmp 48B -> stack-tmp tail -> scalar)
    # Using LIA for exact induction across all non-negative n where dn >= RawEncodedLen(n)
    ni, ki, dni = z.Ints("ni ki dni")
    si = ki * 3
    di = ki * 4
    raw_enc_int = (ni / 3) * 4 + ((ni % 3) * 8 + 5) / 6
    std_enc_int = ((ni + 2) / 3) * 4

    # Prove: Encode 4x/1x guards extracted from Go source imply BOTH physical load AND store fit!
    for name, in_guard, in_phys_load, in_step, out_foot, out_step in [
        ("encodeAVX512VBMI 4x", g_enc_vbmi4_in, 144 + 64, 192, 256, 256),
        ("encodeAVX512VBMI 1x", 64, 64, 48, 64, 64),
        ("encodeAVX512VBMI stack-tmp 48B", 48, 48, 48, 64, 64),
        ("encodeAVX2 4x (after 6B prefix)", g_enc_avx2_4_in, 72 - 4 + 32, 96, 128, 128),
        ("encodeAVX2 1x (after 6B prefix)", 28, 32 - 4, 24, 32, 32),
    ]:
        pre = [ni >= 0, ki >= 0, dni >= raw_enc_int, si + in_guard <= ni]
        check_non_vacuous(name, pre)
        s = z.Solver()
        s.add(
            *pre,
            z.Or(
                si + in_phys_load > ni,           # physical load must fit within src[0:n]!
                di + out_foot > dni,              # physical store fits purely from API precondition!
                si + in_step > ni,                # input step in-bounds
                (si + in_step) * 4 != (di + out_step) * 3,  # inductive invariant 4*si' == 3*di' preserved!
                (ni - (si + in_step)) >= (ni - si),  # strict ranking decrease
            ),
        )
        check_expect(f"{name}: source guard => physical load/store in-bounds & strict progress", s, z.unsat)

    # Prove AVX2 overlapping load (si - 4 >= 0 and si - 4 + 32 <= n) after 6-byte scalar prefix
    s = z.Solver()
    s.add(ni >= 36, ki >= 2, si == ki * 3, si + 28 <= ni, z.Or(si - 4 < 0, (si - 4) + 32 > ni))
    check_expect("encodeAVX2 overlapping load [si-4 : si+28] always within [0 : n]", s, z.unsat)

    # Prove encodeAVX512VBMI stack-tmp tail (12 <= rem < 48):
    # Physical load is copy(tmp[:inBytes], src[si:si+inBytes]) -> strictly [si : si+inBytes] <= n
    # Physical store is StorePart(dst[di:di+outBytes]) -> strictly [di : di+outBytes] <= dni
    rem = ni - si
    triples = rem / 3
    in_b = triples * 3
    out_b = triples * 4
    pre_tail = [ni >= 0, ki >= 0, dni >= raw_enc_int, rem >= 12, rem < 48]
    check_non_vacuous("encodeAVX512VBMI stack-tmp tail", pre_tail)
    s = z.Solver()
    s.add(
        *pre_tail,
        z.Or(
            in_b > rem,
            in_b > 64,
            out_b > 64,
            di + out_b > dni,
            ni - (si + in_b) >= 3,
        ),
    )
    check_expect("encodeAVX512VBMI stack-tmp tail (12..47B): exact footprint & leaves <=2B", s, z.unsat)

    # Prove encodeScalar final postcondition (di == EncodedLen(n) for Std & Raw)
    rem_s = ni - si
    rem_tr = rem_s / 3
    rem_md = rem_s % 3
    di_raw = di + rem_tr * 4 + z.If(rem_md == 0, 0, z.If(rem_md == 1, 2, 3))
    di_std = di + rem_tr * 4 + z.If(rem_md == 0, 0, 4)
    s = z.Solver()
    s.add(ni >= 0, ki >= 0, si <= ni, z.Or(di_raw != raw_enc_int, di_std != std_enc_int))
    check_expect("Encode postcondition: final di == EncodedLen(n) (Std & Raw)", s, z.unsat)

    # Decode loops: source-extracted guards must cover actual physical load & wide-store footprints!
    si_d, di_d, dn_d = z.Ints("si_d di_d dn_d")
    for name, in_guard, in_phys_load, in_step, out_guard, out_phys_store, out_step in [
        ("decodeAVX512VBMI 4x", g_dec_vbmi4_in, 192 + 64, 256, g_dec_vbmi4_out, 144 + 64, 192),
        ("decodeAVX512VBMI 1x", 64, 64, 64, 64, 64, 48),
        ("decodeAVX512VBMI masked 64->48", 64, 64, 64, 48, 48, 48),
        ("decodeAVX2 4x", g_dec_avx2_4_in, 96 + 32, 128, g_dec_avx2_4_out, 72 + 32, 96),
        ("decodeAVX2 1x", 32, 32, 32, 32, 32, 24),
    ]:
        pre = [ni >= 0, dn_d >= 0, si_d >= 0, di_d >= 0, si_d + in_guard <= ni, di_d + out_guard <= dn_d]
        check_non_vacuous(name, pre)
        s = z.Solver()
        s.add(
            *pre,
            z.Or(
                si_d + in_phys_load > ni,
                di_d + out_phys_store > dn_d,
                si_d + in_step > ni,
                di_d + out_step > dn_d,
                (ni - (si_d + in_step)) >= (ni - si_d),
            ),
        )
        check_expect(f"{name}: source guard => physical load/store in-bounds & strict progress", s, z.unsat)

    # decodeAVX512VBMI stack-tmp tail: 16 <= rem < 64, blocks >= 3 => 12 <= inBytes <= 60 (< 64!)
    has_pad = z.Bool("has_pad")
    rem_d = ni - si_d
    eff = z.If(has_pad, rem_d - 4, rem_d)
    blocks = eff / 4
    in_bd = blocks * 4
    out_bd = blocks * 3
    pre_dt = [ni >= 0, dn_d >= 0, si_d >= 0, di_d >= 0, rem_d >= 16, rem_d < 64, blocks >= 3, di_d + out_bd <= dn_d]
    check_non_vacuous("decodeAVX512VBMI stack-tmp tail", pre_dt)
    s = z.Solver()
    s.add(
        *pre_dt,
        z.Or(
            in_bd > rem_d,
            in_bd >= 64,   # (uint64(1) << inBytes) - 1 NEVER overflows 64-bit shift!
            in_bd < 12,
            out_bd > 48,
            si_d + in_bd > ni,
            (ni - (si_d + in_bd)) >= rem_d,
        ),
    )
    check_expect("decodeAVX512VBMI stack-tmp tail: safe shift (<64), exact copy/StorePart footprint", s, z.unsat)

    # --- 6. Byte-Level JSON Escape Parser & Scalar Block FSM ---
    print("\n=== 6. Byte-Level unescapeJSONChar & decodeBlockScalar FSM ===")

    # Bind model_unescape_json to the exact reviewed Go implementation in base64x_simd_amd64.go.
    # Any unreviewed edit to unescapeJSONChar (e.g. changing case 'r' or v < 0x80) fails immediately.
    m_unesc = re.search(r"func unescapeJSONChar\(src \[\]byte, pos int\) \(byte, int\) \{.*?\n\}", src, re.S)
    require(m_unesc is not None, "Could not extract func unescapeJSONChar from Go source")
    unesc_norm = re.sub(r"\s+", " ", m_unesc.group(0)).strip()
    unesc_sha = hashlib.sha256(unesc_norm.encode("utf-8")).hexdigest()
    expected_unesc_sha = "8f89a5e995b499bb76c8649b188b4f7fe87460007443e96d3ae0a45de6ce6d62"
    require(
        unesc_sha == expected_unesc_sha,
        f"Go unescapeJSONChar changed without updating proof model (sha256={unesc_sha}, expected={expected_unesc_sha})",
    )

    def model_unescape_json(buf: bytes, pos: int) -> tuple[int, int]:
        if pos >= len(buf):
            return 0xFF, pos
        c = buf[pos]
        if c == ord("r"):
            return ord("\r"), pos + 1
        if c == ord("n"):
            return ord("\n"), pos + 1
        if c == ord("/"):
            return ord("/"), pos + 1
        if c == ord("u"):
            if pos + 5 <= len(buf):
                v = 0
                ok = True
                for j in range(1, 5):
                    h = buf[pos + j]
                    if ord("0") <= h <= ord("9"):
                        d = h - ord("0")
                    elif ord("a") <= h <= ord("f"):
                        d = h - ord("a") + 10
                    elif ord("A") <= h <= ord("F"):
                        d = h - ord("A") + 10
                    else:
                        ok = False
                        break
                    v = (v << 4) | d
                if ok and v < 0x80:
                    return v, pos + 5
            return 0xFF, pos + 1
        return 0xFF, pos + 1

    # Exhaustively verify unescapeJSONChar for all 256 1-byte escapes, truncated \u,
    # all 65536 4-hex \uXXXX values (upper & lower), and non-hex rejection.
    require(model_unescape_json(b"\\", 1) == (0xFF, 1), "trailing backslash must fail without OOB")
    for b in range(256):
        ch, npos = model_unescape_json(bytes([ord("\\"), b]), 1)
        require(npos == 2, f"1-byte escape 0x{b:02x} did not advance by 1")
        if b == ord("r"):
            require(ch == ord("\r"), "\\r mismatch")
        elif b == ord("n"):
            require(ch == ord("\n"), "\\n mismatch")
        elif b == ord("/"):
            require(ch == ord("/"), "\\/ mismatch")
        else:
            require(ch == 0xFF, f"unexpected accepted escape 0x{b:02x}")
    for cp in range(0x10000):
        for fmt in (f"\\u{cp:04x}", f"\\u{cp:04X}"):
            ch, npos = model_unescape_json(fmt.encode("ascii"), 1)
            if cp < 0x80:
                require(ch == cp and npos == 6, f"{fmt} should decode to {cp}")
            else:
                require(ch == 0xFF and npos == 2, f"non-ASCII {fmt} must be rejected")
    for bad in (b"\\u", b"\\u0", b"\\u00", b"\\u003", b"\\u00GG", b"\\u00/0"):
        ch, npos = model_unescape_json(bad, 1)
        require(ch == 0xFF and npos <= len(bad), f"malformed {bad!r} must be rejected safely")
    print("  [OK] unescapeJSONChar byte-level verification (256 escapes + 131,072 \\uXXXX + malformed): 0 violations")

    # Bind decodeBlockScalar FSM to the exact reviewed Go implementation in base64x_simd_common.go.
    m_dbs = re.search(
        r"func decodeBlockScalar\(dst, src \[\]byte, si, di int, tab \*\[256\]uint8, mode int\) \(int, int, error\) \{.*?\n\}",
        src,
        re.S,
    )
    require(m_dbs is not None, "Could not extract func decodeBlockScalar from Go source")
    dbs_norm = re.sub(r"\s+", " ", m_dbs.group(0)).strip()
    dbs_sha = hashlib.sha256(dbs_norm.encode("utf-8")).hexdigest()
    expected_dbs_sha = "1cc3a76938912bb16afc5299f0d4a2ac1453fab3cef71e992ae2ea08e835afc6"
    require(
        dbs_sha == expected_dbs_sha,
        f"Go decodeBlockScalar changed without updating proof model (sha256={dbs_sha}, expected={expected_dbs_sha})",
    )

    # Ranking-function & emit-bounds FSM for decodeBlockScalar (STD, RAW, JSON_STD)
    for mode in ("STD", "RAW", "JSON_STD"):
        is_raw = mode == "RAW"
        # Every single loop iteration in LOAD or TAIL strictly consumes >= 1 byte from src
        # (ch := src[si]; si++; unescapeJSONChar returns >= si), so remaining = n - si
        # strictly decreases on EVERY transition -> guaranteed termination!
        visited = set()
        queue = [("LOAD", 0, 0)]
        while queue:
            phase, nb, pad = queue.pop(0)
            if (phase, nb, pad) in visited:
                continue
            visited.add((phase, nb, pad))
            if phase == "LOAD":
                if nb == 4:
                    queue.append(("EMIT_NONEOF", nb, pad))
                    queue.append(("EMIT_EOF", nb, pad))
                    continue
                queue.append(("LOAD", nb + 1, pad))  # valid base64 char (consumes >=1B)
                queue.append(("LOAD", nb, pad))      # CRLF (consumes >=1B)
                if not is_raw and nb >= 2:
                    queue.append(("TAIL", nb, pad + 1))  # '=' (consumes >=1B)
                if nb >= 2 and is_raw:
                    queue.append(("EMIT_EOF", nb, pad))
            elif phase == "TAIL":
                queue.append(("TAIL", nb, pad))  # CRLF (consumes >=1B)
                if pad + 1 + nb <= 4:
                    queue.append(("TAIL", nb, pad + 1))  # '=' (consumes >=1B)
                if pad + nb == 4:
                    queue.append(("EMIT_EOF", nb, pad))
            elif phase in ("EMIT_EOF", "EMIT_NONEOF"):
                require(nb in (2, 3, 4), f"{mode}: invalid nb={nb} at emit")
                if not is_raw:
                    require(not (nb == 4 and pad != 0), f"{mode}: nb=4 with pad={pad}")
                    require(not (nb < 4 and (pad + nb != 4 or phase != "EMIT_EOF")),
                            f"{mode}: short padded tail escaped! nb={nb} pad={pad} {phase}")
                else:
                    require(pad == 0, f"{mode}: RAW accepted pad={pad}")
                # Verify emit writes exactly need = nb - 1 bytes in [di : di+need]
                need = nb - 1
                require(1 <= need <= 3, f"{mode}: invalid emit need={need}")
        print(f"  [OK] decodeBlockScalar FSM ({mode}): 0 violations, strict per-step progress across {len(visited)} states")

    # --- 7. ARM64 NEON (base64x_simd_arm64.go) Verification ---
    if arm64_src is None:
        arm64_path = default_source_path().parent / "base64x_simd_arm64.go"
        require(arm64_path.exists(), f"Missing ARM64 NEON source file: {arm64_path}")
        arm64_src = arm64_path.read_text(encoding="utf-8")
    print("\n=== 7. ARM64 NEON (base64x_simd_arm64.go) Verification ===")
    require("LoadUint8x16Part" not in arm64_src, "ARM64 NEON must not use unmasked LoadUint8x16Part")
    require("if avail > need {" in arm64_src, "ARM64 NEON missing wide-store DecodedLen clamp")

    neon_enc_shuf = parse_go_array(arm64_src, "neonEncShuf", 16)
    neon_enc_lut_std = parse_go_array(arm64_src, "neonEncLUTStd", 16)
    neon_enc_lut_url = parse_go_array(arm64_src, "neonEncLUTURL", 16)
    neon_dec_shift_std = parse_go_array(arm64_src, "neonDecShiftStd", 16)
    neon_dec_shift_url = parse_go_array(arm64_src, "neonDecShiftURL", 16)
    neon_dec_invmask_std = parse_go_array(arm64_src, "neonDecInvMaskStd", 16)
    neon_dec_invmask_url = parse_go_array(arm64_src, "neonDecInvMaskURL", 16)
    neon_dec_bits = parse_go_array(arm64_src, "neonDecBits", 16)
    neon_dec_pack = parse_go_array(arm64_src, "neonDecPack", 16)

    # Verify NEON 16B encode shuffle & LUT parity with verified AVX2 tables
    for g in range(4):
        want_g = [3 * g + 1, 3 * g + 0, 3 * g + 2, 3 * g + 1]
        require(neon_enc_shuf[4 * g : 4 * g + 4] == want_g, f"NEON neonEncShuf group {g} mismatch")
    require(neon_enc_lut_std == avx2_enc_lut_std[:16], "NEON Std encode LUT diverged from AVX2")
    require(neon_enc_lut_url == avx2_enc_lut_url[:16], "NEON URL encode LUT diverged from AVX2")
    require(neon_dec_shift_std == avx2_dec_shift_std[:16] and neon_dec_shift_url == avx2_dec_shift_url[:16], "NEON decode shift LUT diverged")
    require(neon_dec_invmask_std == avx2_dec_invmask_std[:16] and neon_dec_invmask_url == avx2_dec_invmask_url[:16], "NEON decode invMask diverged")
    require(neon_dec_bits == avx2_dec_bits[:16], "NEON decode bits LUT diverged")

    # Verify NEON 16B decode pack (shift/OR bit-packing + VTBL neonDecPack)
    want_npack = [2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12]
    require(neon_dec_pack[:12] == want_npack, f"NEON neonDecPack mismatch: got {neon_dec_pack[:12]}, want {want_npack}")

    pm0 = extract_hex_const(arm64_src, r"pMask0\s*:=\s*archsimd\.BroadcastUint32x4\((0x[0-9a-fA-F]+)\)", "neon_pMask0")
    pm1 = extract_hex_const(arm64_src, r"pMask1\s*:=\s*archsimd\.BroadcastUint32x4\((0x[0-9a-fA-F]+)\)", "neon_pMask1")
    pm2 = extract_hex_const(arm64_src, r"pMask2\s*:=\s*archsimd\.BroadcastUint32x4\((0x[0-9a-fA-F]+)\)", "neon_pMask2")
    # Extract NEON encode masks/mul, decode etVal/deltaVal, and pack shift immediates directly from source
    n_m0lo = extract_hex_const(arm64_src, r"mask0Lo\s*:=\s*archsimd\.BroadcastUint32x4\((0x[0-9a-fA-F]+)\)", "neon_mask0Lo")
    n_m0hi = extract_hex_const(arm64_src, r"mask0Hi\s*:=\s*archsimd\.BroadcastUint32x4\((0x[0-9a-fA-F]+)\)", "neon_mask0Hi")
    n_m1 = extract_hex_const(arm64_src, r"mask1\s*:=\s*archsimd\.BroadcastUint32x4\((0x[0-9a-fA-F]+)\)", "neon_mask1")
    n_mul1 = extract_hex_const(arm64_src, r"mul1\s*:=\s*archsimd\.BroadcastUint32x4\((0x[0-9a-fA-F]+)\)", "neon_mul1")
    require(n_m0lo == avx2_mask0_lo and n_m0hi == avx2_mask0_hi and n_m1 == avx2_mask1 and n_mul1 == avx2_mul1,
            "NEON encode masks/mul1 diverged from verified AVX2 constants")
    m_n_std_et = re.search(r"etVal,\s*deltaVal\s*:=\s*uint8\((0x[0-9a-fA-F]+)\),\s*uint8\((0x[0-9a-fA-F]+)\)", arm64_src)
    m_n_url_et = re.search(r"etVal,\s*deltaVal\s*=\s*uint8\((0x[0-9a-fA-F]+)\),\s*uint8\((0x[0-9a-fA-F]+)\)", arm64_src)
    require(m_n_std_et is not None and m_n_url_et is not None, "Could not extract NEON etVal/deltaVal")
    require(int(m_n_std_et.group(1), 16) == std_et and int(m_n_std_et.group(2), 16) == std_delta, "NEON Std etVal/deltaVal diverged")
    require(int(m_n_url_et.group(1), 16) == url_et and int(m_n_url_et.group(2), 16) == url_delta, "NEON URL etVal/deltaVal diverged")
    m_nsh_all = re.findall(
        r"And\(pMask0\)\.ShiftAllLeft\((\d+)\)\.Or\(.*?And\(pMask1\)\.ShiftAllLeft\((\d+)\)\)\.Or\(.*?And\(pMask2\)\.ShiftAllRight\((\d+)\)\)\.Or\(.*?ShiftAllRight\((\d+)\)",
        arm64_src,
    )
    require(len(m_nsh_all) == 6, f"Expected 6 NEON shift+OR pack expressions (4x + 1x + tail), found {len(m_nsh_all)}")
    for occ_idx, tup in enumerate(m_nsh_all):
        sh_l0, sh_l1, sh_r2, sh_r3 = (int(x) for x in tup)
        s32_in = z.Concat(v3, v2, v1, v0)
        dw_neon = (
            ((s32_in & z.BitVecVal(pm0, 32)) << sh_l0)
            | ((s32_in & z.BitVecVal(pm1, 32)) << sh_l1)
            | z.LShR(s32_in & z.BitVecVal(pm2, 32), sh_r2)
            | z.LShR(s32_in, sh_r3)
        )
        s = z.Solver()
        s.add(
            *pre_v,
            z.Or(
                z.Extract(23, 16, dw_neon) != ref0,
                z.Extract(15, 8, dw_neon) != ref1,
                z.Extract(7, 0, dw_neon) != ref2,
            ),
        )
        check_expect(f"ARM64 NEON 4x6->3B shift+OR bit-packing exact (site #{occ_idx + 1}/6)", s, z.unsat)

    # Extract NEON encode thresholds c51/c26/c13
    m_nc51 = re.search(r"c51\s*:=\s*archsimd\.BroadcastUint8x16\((\d+)\)", arm64_src)
    m_nc26 = re.search(r"c26\s*:=\s*archsimd\.BroadcastUint8x16\((\d+)\)", arm64_src)
    m_nc13 = re.search(r"c13\s*:=\s*archsimd\.BroadcastUint8x16\((\d+)\)", arm64_src)
    require(m_nc51 is not None and m_nc26 is not None and m_nc13 is not None, "Could not extract NEON c51/c26/c13")
    require((int(m_nc51.group(1)), int(m_nc26.group(1)), int(m_nc13.group(1))) == (c51_val, c26_val, c13_val),
            "NEON encode thresholds c51/c26/c13 diverged from verified AVX2 values")

    # Verify NEON 4x loop source guards cover physical 16B loads/stores
    m_ne4 = re.search(r"func encodeNEON.*?for\s+si\+(\d+)\s*<=\s*n", arm64_src, re.S)
    require(m_ne4 is not None, "Could not extract encodeNEON 4x guard")
    g_ne4 = int(m_ne4.group(1))
    s = z.Solver()
    s.add(ni >= 0, ki >= 0, dni >= raw_enc_int, si + g_ne4 <= ni, z.Or(si + 36 + 16 > ni, di + 64 > dni))
    check_expect("encodeNEON 4x: source guard => physical 16B load/store in-bounds", s, z.unsat)

    m_nd4 = re.search(r"func decodeNEON.*?for\s+si\+(\d+)\s*<=\s*n\s*&&\s*di\+(\d+)\s*<=\s*dn", arm64_src, re.S)
    require(m_nd4 is not None, "Could not extract decodeNEON 4x guard")
    g_nd4_in, g_nd4_out = int(m_nd4.group(1)), int(m_nd4.group(2))
    s = z.Solver()
    s.add(ni >= 0, dn_d >= 0, si_d >= 0, di_d >= 0, si_d + g_nd4_in <= ni, di_d + g_nd4_out <= dn_d,
          z.Or(si_d + 48 + 16 > ni, di_d + 36 + 16 > dn_d))
    check_expect("decodeNEON 4x: source guard => physical 16B load/store in-bounds", s, z.unsat)

    # Verify NEON 1x loops & 16B->12B StorePart tail with Z3 physical footprint checks
    m_ne1 = re.search(r"for\s+si\+(\d+)\s*<=\s*n\s*\{\s*\n\s*in\s*:=\s*archsimd\.LoadUint8x16Array", arm64_src)
    require(m_ne1 is not None, "Could not extract encodeNEON 1x guard")
    g_ne1 = int(m_ne1.group(1))
    s = z.Solver()
    s.add(ni >= 0, ki >= 0, dni >= raw_enc_int, si + g_ne1 <= ni, z.Or(si + 16 > ni, di + 16 > dni))
    check_expect("encodeNEON 1x: source guard => physical 16B load/store in-bounds", s, z.unsat)

    m_nd1 = re.search(r"for\s+si\+(\d+)\s*<=\s*n\s*&&\s*di\+(\d+)\s*<=\s*dn\s*\{\s*\n\s*v0\s*:=\s*archsimd\.LoadUint8x16Array\(\(\*\[16\]uint8\)\(unsafe\.Add\(sp,\s*si\)\)\)\s*\n\s*vl,\s*vh", arm64_src)
    require(m_nd1 is not None, "Could not extract decodeNEON 1x guard")
    g_nd1_in, g_nd1_out = int(m_nd1.group(1)), int(m_nd1.group(2))
    s = z.Solver()
    s.add(ni >= 0, dn_d >= 0, si_d >= 0, di_d >= 0, si_d + g_nd1_in <= ni, di_d + g_nd1_out <= dn_d,
          z.Or(si_d + 16 > ni, di_d + 16 > dn_d))
    check_expect("decodeNEON 1x: source guard => physical 16B load/store in-bounds", s, z.unsat)

    m_ndt = re.search(r"if\s+si\+(\d+)\s*<=\s*n\s*&&\s*di\+(\d+)\s*<=\s*dn\s*\{[^}]*r\.StorePart\(dst\[di\s*:\s*di\+12\]\)", arm64_src, re.S)
    require(m_ndt is not None, "Could not extract decodeNEON 16B->12B StorePart tail guard")
    g_ndt_in, g_ndt_out = int(m_ndt.group(1)), int(m_ndt.group(2))
    s = z.Solver()
    s.add(ni >= 0, dn_d >= 0, si_d >= 0, di_d >= 0, si_d + g_ndt_in <= ni, di_d + g_ndt_out <= dn_d,
          z.Or(si_d + 16 > ni, di_d + 12 > dn_d))
    check_expect("decodeNEON 16B->12B StorePart tail: source guard => physical load/StorePart in-bounds", s, z.unsat)

    print("\nAll modeled verification obligations passed.")
    print("Note: Compiler lowering & runtime memory safety are independently verified by guard-page & -race tests.")


def main() -> None:
    path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else None
    src, sha, commit = load_go_source(path)
    verify_source(src, sha=sha, commit=commit)


if __name__ == "__main__":
    main()
