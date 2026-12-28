#!/usr/bin/env python3
"""
Targeted mutation tests for `verification/verify_asm.py`.

Confirms that corrupting the compiled Go 1.28+ AMD64 or ARM64 disassembly
triggers the exact expected Tier 1 property gate or Tier 2 Z3 counterexample
(`got sat, expected unsat`).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_asm


def _mutate_in_func(asm_text: str, func_sub: str, old: str, new: str, mode: str) -> str:
    """Mutate `old` -> `new` inside the `TEXT ...<func_sub>...` block."""
    start = asm_text.find(f"TEXT github.com/cloudwego/base64x.{func_sub}")
    if start < 0:
        raise AssertionError(f"Function {func_sub} not found in objdump")
    nxt = asm_text.find("\nTEXT ", start + 1)
    end = len(asm_text) if nxt < 0 else nxt
    body = asm_text[start:end]
    if old not in body:
        raise AssertionError(f"Pattern {old!r} not found in {func_sub}")
    if mode == "first":
        body = body.replace(old, new, 1)
    elif mode == "all_after_first":
        # Keep the first occurrence (so Tier 1 existence check still passes)
        # while mutating all subsequent occurrences (including the 1x kernel).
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
                "inject AVX-512 VPERMB into encodeAVX2",
                "encodeAVX2(SB)",
                "VPSHUFB ",
                "VPERMB Z0, Z1, Z2 # ",
                "first",
                "ISA purity violation: AVX-512 mnemonic VPERMB leaked",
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
                "Tier 2 ASM->Z3 encodeAVX512VBMI 1x (Std, all 2^24): got sat, expected unsat",
            ),
            (
                "corrupt encodeAVX2 VPSRLD $0xa -> $0x9 (Z3 sat)",
                "encodeAVX2(SB)",
                "VPSRLD $0xa,",
                "VPSRLD $0x9,",
                "all_after_first",
                "Tier 2 ASM->Z3 encodeAVX2 1x (Std, both 128b lanes, all 2^24): got sat, expected unsat",
            ),
            (
                "corrupt decodeAVX512VBMI madd1 immediate (Z3 sat)",
                "decodeAVX512VBMI(SB)",
                "MOVL $0x1400140,",
                "MOVL $0x1400141,",
                "first",
                "Tier 2 ASM->Z3 decodeAVX512VBMI 1x decode+pack (Std, all 64^4 quads): got sat, expected unsat",
            ),
            (
                "corrupt decodeAVX2 Std special delta -3 -> -2 (Z3 sat)",
                "decodeAVX2(SB)",
                "MOVL $-0x3,",
                "MOVL $-0x2,",
                "first",
                "Tier 2 ASM->Z3 decodeAVX2 1x decode+pack (Std, all 64^4 quads): got sat, expected unsat",
            ),
            (
                "corrupt encodeAVX512VBMI 1x stride $0x30 -> $0x2f",
                "encodeAVX512VBMI(SB)",
                "ADDQ $0x30,",
                "ADDQ $0x2f,",
                "first",
                "Vectorization/stride check failed in github.com/cloudwego/base64x.encodeAVX512VBMI(SB): missing ADDQ $0x30",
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
                "Tier 2 ASM->Z3 encodeNEON 1x (Std, all 2^24): got sat, expected unsat",
            ),
            (
                "corrupt decodeNEON 1x VSHL $18 -> $17 (Z3 sat)",
                "decodeNEON(SB)",
                "VSHL $18,",
                "VSHL $17,",
                "all_after_first",
                "Tier 2 ASM->Z3 decodeNEON 1x decode+pack (Std, all 64^4 quads): got sat, expected unsat",
            ),
            (
                "corrupt decodeNEON nibble mask $15 -> $14 (Z3 sat)",
                "decodeNEON(SB)",
                "VMOVI $15,",
                "VMOVI $14,",
                "first",
                "Tier 2 ASM->Z3 decodeNEON 1x validate (Std, all 256 bytes): got sat, expected unsat",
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
    print(f"ALL {len(cases)} {arch.upper()} ASSEMBLY MUTATIONS CAUGHT!")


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
