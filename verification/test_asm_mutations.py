#!/usr/bin/env python3
"""
Targeted mutation tests for `verification/verify_asm.py` (18 mutations: 11 AMD64 + 7 ARM64).

Confirms that corrupting the compiled Go 1.28+ AMD64 or ARM64 disassembly or ELF
constant tables triggers the exact expected Tier 1 property gate, CFG/reduction
check, or Tier 2 Z3 counterexample (`got sat, expected unsat`).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import re
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_asm


def _mutate_in_func(asm_text: str, func_sub: str, old: str, new: str, mode: str) -> str:
    start = asm_text.find(f"TEXT github.com/cloudwego/base64x.{func_sub}")
    if start < 0:
        raise AssertionError(f"Function {func_sub} not found in objdump")
    nxt = asm_text.find("\nTEXT ", start + 1)
    end = len(asm_text) if nxt < 0 else nxt
    body = asm_text[start:end]
    if mode == "regex_first":
        new_body, n = re.subn(old, new, body, count=1)
        if n != 1:
            raise AssertionError(f"Regex {old!r} not found in {func_sub}")
        return asm_text[:start] + new_body + asm_text[end:]
    if mode == "regex_all":
        new_body, n = re.subn(old, new, body)
        if n == 0:
            raise AssertionError(f"Regex {old!r} not found in {func_sub}")
        return asm_text[:start] + new_body + asm_text[end:]
    if old not in body:
        raise AssertionError(f"Pattern {old!r} not found in {func_sub}")
    if mode == "first":
        body = body.replace(old, new, 1)
    elif mode == "all_after_first":
        first = body.find(old) + len(old)
        if old not in body[first:]:
            raise AssertionError(f"Expected >=2 occurrences of {old!r} in {func_sub}")
        body = body[:first] + body[first:].replace(old, new)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return asm_text[:start] + body + asm_text[end:]


def run_mutations(arch: str, binary: str, asm_text: str) -> None:
    if arch == "amd64":
        cases = [
            (
                "inject AVX-512 VPERMB mnemonic into encodeAVX2",
                "encodeAVX2(SB)",
                "VPSHUFB ",
                "VPERMB Z0, Z1, Z2 # ",
                "first",
                "ISA purity violation: AVX-512 mnemonic VPERMB leaked",
            ),
            (
                "inject EVEX 0x62 machine code prefix into encodeAVX2",
                "encodeAVX2(SB)",
                r"(\t0x[0-9a-f]+\t+)([0-9a-f]{4,})(\t+VPSHUFB )",
                r"\g<1>62f27d48\g<3>",
                "regex_first",
                "ISA purity violation: EVEX 0x62 machine code",
            ),
            (
                "inject AVX-512VL Y16 register into encodeAVX2",
                "encodeAVX2(SB)",
                r"VPAND Y0, Y\d+, Y\d+",
                "VPAND Y0, Y16, Y16",
                "regex_first",
                "ISA purity violation: AVX-512 register Y16 leaked",
            ),
            (
                "inject runtime.makeslice call into encodeAVX512VBMI",
                "encodeAVX512VBMI(SB)",
                "CALL github.com/cloudwego/base64x.encodeScalar(SB)",
                "CALL runtime.makeslice(SB)",
                "first",
                "Forbidden allocation/runtime call runtime.makeslice(SB)",
            ),
            (
                "corrupt encodeAVX512VBMI shift0 immediate (Z3 sat)",
                "encodeAVX512VBMI(SB)",
                "MOVL $0x6000a,",
                "MOVL $0x60009,",
                "first",
                "Tier 2 ASM->Z3 encodeAVX512VBMI 1x (Std, all 16 groups/64B, all 2^24): got sat, expected unsat",
            ),
            (
                "corrupt encodeAVX2 1x VPSRLD $0xa -> $0x9 (Z3 sat)",
                "encodeAVX2(SB)",
                "VPSRLD $0xa,",
                "VPSRLD $0x9,",
                "all_after_first",
                "Tier 2 ASM->Z3 encodeAVX2 1x (Std, all 8 groups/32B, all 2^24): got sat, expected unsat",
            ),
            (
                "corrupt decodeAVX512VBMI madd1 immediate (Z3 sat)",
                "decodeAVX512VBMI(SB)",
                "MOVL $0x1400140,",
                "MOVL $0x1400141,",
                "first",
                "Tier 2 ASM->Z3 decodeAVX512VBMI 1x decode+pack (Std, all 16 groups/48B, all 64^4 quads): got sat, expected unsat",
            ),
            (
                "corrupt decodeAVX512VBMI 1x TESTQ -> TESTL (drops upper 32 error bits)",
                "decodeAVX512VBMI(SB)",
                r"TESTQ (R\d+), \1",
                r"TESTL \1, \1",
                "regex_all",
                "decodeAVX512VBMI 1x must test all 64 error bits via TESTQ",
            ),
            (
                "corrupt decodeAVX512VBMI urlEncoding BTL $0x0 -> $0x1",
                "decodeAVX512VBMI(SB)",
                "BTL $0x0,",
                "BTL $0x1,",
                "first",
                "AMD64 urlEncoding dispatch must test bit $0x0",
            ),
            (
                "corrupt decodeAVX2 URL special delta $0x21 -> $0x22 (URL branch Z3 sat)",
                "decodeAVX2(SB)",
                "MOVL $0x21,",
                "MOVL $0x22,",
                "first",
                "Tier 2 ASM->Z3 decodeAVX2 1x decode+pack (URL, all 8 groups/24B, all 64^4 quads): got sat, expected unsat",
            ),
        ]
    else:
        cases = [
            (
                "inject runtime.makeslice call into encodeNEON",
                "encodeNEON(SB)",
                "CALL github.com/cloudwego/base64x.encodeScalar(SB)",
                "CALL runtime.makeslice(SB)",
                "first",
                "Forbidden allocation/runtime call runtime.makeslice(SB)",
            ),
            (
                "corrupt encodeNEON 1x VUSHR $10 -> $9 (Z3 sat)",
                "encodeNEON(SB)",
                "VUSHR $10,",
                "VUSHR $9,",
                "all_after_first",
                "Tier 2 ASM->Z3 encodeNEON 1x (Std, all 4 groups/16B, all 2^24): got sat, expected unsat",
            ),
            (
                "corrupt encodeNEON 1x VADD .B16 -> .H8 arrangement",
                "encodeNEON(SB)",
                r"VADD (V\d+)\.B16, (V\d+)\.B16, (V\d+)\.B16",
                r"VADD \1.H8, \2.H8, \3.H8",
                "regex_all",
                "ARM64 byte-vector instruction must use .B16 arrangement",
            ),
            (
                "corrupt encodeNEON urlEncoding TBZ $0 -> $1",
                "encodeNEON(SB)",
                "TBZ $0,",
                "TBZ $1,",
                "first",
                "ARM64 urlEncoding dispatch TBZ must test bit $0",
            ),
            (
                "corrupt decodeNEON 1x VSHL $18 -> $17 (Z3 sat)",
                "decodeNEON(SB)",
                "VSHL $18,",
                "VSHL $17,",
                "all_after_first",
                "Tier 2 ASM->Z3 decodeNEON 1x decode+pack (Std, all 4 groups/12B, all 64^4 quads): got sat, expected unsat",
            ),
            (
                "corrupt decodeNEON 1x VMOV D[1] -> D[0] (drops upper 8 error bytes)",
                "decodeNEON(SB)",
                r"VMOV (V\d+)\.D\[1\], (R\d+)",
                r"VMOV \1.D[0], \2",
                "regex_all",
                "decodeNEON 1x must extract BOTH",
            ),
            (
                "corrupt decodeNEON nibble mask $15 -> $14 (Z3 sat)",
                "decodeNEON(SB)",
                "VMOVI $15,",
                "VMOVI $14,",
                "first",
                "Tier 2 ASM->Z3 decodeNEON 1x validate (Std, all 16 bytes + D[0]/D[1]+ORR+TST): got sat, expected unsat",
            ),
        ]

    for name, func_sub, old, new, mode, expected_sub in cases:
        mutated = _mutate_in_func(asm_text, func_sub, old, new, mode)
        caught = None
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                verify_asm.verify_binary(arch, binary, asm_text=mutated)
        except AssertionError as exc:
            caught = str(exc)
        if caught is None:
            raise AssertionError(f"MUTATION ESCAPED ({arch}): {name}")
        if expected_sub not in caught:
            raise AssertionError(
                f"MUTATION WRONG REASON ({arch}): {name}\n  expected: {expected_sub}\n  got:      {caught}"
            )
        print(f"[CAUGHT {arch}] {name}")

    total = len(cases)
    if arch == "amd64":
        # Binary ELF mutation: corrupt avx2DecPerm[1] from 1 -> 0 in a temp copy of the ELF
        elf = verify_asm.ELF64Binary(binary, expected_arch="amd64")
        va, _ = elf.syms_by_name["github.com/cloudwego/base64x.avx2DecPerm"]
        file_off = None
        for seg_va, fsz, _msz, foff in elf.segs:
            if seg_va <= va and va + 32 <= seg_va + fsz:
                file_off = foff + (va - seg_va)
                break
        if file_off is None:
            raise AssertionError("Could not locate avx2DecPerm in file-backed ELF segment")
        raw = bytearray(Path(binary).read_bytes())
        assert struct.unpack_from("<I", raw, file_off + 4)[0] == 1
        struct.pack_into("<I", raw, file_off + 4, 0)
        with tempfile.NamedTemporaryFile(suffix=".test") as tf:
            tf.write(raw)
            tf.flush()
            caught = None
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    verify_asm.verify_binary("amd64", tf.name, asm_text=asm_text)
            except AssertionError as exc:
                caught = str(exc)
            if caught is None or "Tier 2 ASM->Z3 decodeAVX2 1x decode+pack (Std, all 8 groups/24B, all 64^4 quads): got sat, expected unsat" not in caught:
                raise AssertionError(f"ELF avx2DecPerm[1]=0 mutation escaped or wrong reason: {caught}")
            print("[CAUGHT amd64] corrupt ELF avx2DecPerm[1] = 0 (cross-lane VPERMD Z3 sat)")
            total += 1

    print(f"ALL {total} {arch.upper()} ASSEMBLY MUTATIONS CAUGHT!")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run targeted mutation tests against verify_asm.py")
    ap.add_argument("--arch", choices=("amd64", "arm64"), required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--asm", help="Optional pre-dumped objdump text")
    ap.add_argument("--go", default="go")
    args = ap.parse_args()
    if args.asm:
        asm_text = Path(args.asm).read_text()
    else:
        pat = r"base64x\.(encodeAVX|decodeAVX)" if args.arch == "amd64" else r"base64x\.(encodeNEON|decodeNEON)"
        asm_text = verify_asm.run_objdump(args.go, args.binary, pat)
    run_mutations(args.arch, args.binary, asm_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
