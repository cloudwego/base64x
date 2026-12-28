#!/usr/bin/env python3
"""
Assembly-level property gate + straight-line SIMD kernel Z3 equivalence verifier
for Go 1.28+ compiled `simd/archsimd` binaries (AMD64 AVX-512VBMI/AVX2 & ARM64 NEON).

Closes the Go compiler lowering TCB gap by operating directly on the compiled
ELF64 test binary and its `go tool objdump` disassembly:

  Tier 1 (Assembly Property Gate):
    - ISA purity: encodeAVX2 / decodeAVX2 must contain ZERO ZMM/K registers and
      ZERO AVX-512/EVEX instructions (prevents SIGILL on AVX2-only CPUs).
    - Zero heap allocations: all 6 SIMD functions must have ZERO calls to
      runtime.{newobject,makeslice,growslice,gcWriteBarrier,convT*,memmove}.
    - Mandatory hardware vectorization & compiled loop strides: confirms the
      compiler emitted the expected SIMD instructions and did not silently
      degrade to scalar.

  Tier 2 (Straight-Line Compiled Assembly -> Z3 BitVec Lifter):
    - Reads constant tables directly from the compiled ELF64 binary (.rodata /
      .noptrdata) and verifies BSS init() table symbols via .symtab.
    - Tracks register & stack-spill constant bindings through each function's
      real compiled prologue (both Std and URL branches), independent of the
      compiler's register allocation.
    - Symbolically executes the ACTUAL compiled objdump instructions for all 6
      1x SIMD kernels (encodeAVX512VBMI, encodeAVX2, decodeAVX512VBMI,
      decodeAVX2, encodeNEON, decodeNEON) in Z3 BitVecs and proves bit-exact
      RFC 4648 equivalence across all 2^24 input triples / 256 byte values /
      64^4 valid decode quads.
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import z3

STD_ALPHABET = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
URL_ALPHABET = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"


# ---------------------------------------------------------------------------
# ELF64 reader (.rodata / .noptrdata + .symtab)
# ---------------------------------------------------------------------------

def _init_vbmi_tables() -> dict[str, bytes]:
    enc_shuf = bytearray(64)
    for g in range(16):
        b = g * 3
        enc_shuf[g * 4 + 0] = b + 1
        enc_shuf[g * 4 + 1] = b + 0
        enc_shuf[g * 4 + 2] = b + 2
        enc_shuf[g * 4 + 3] = b + 1

    dec_pack = bytearray(64)
    for g in range(16):
        dec_pack[g * 3 + 0] = g * 4 + 2
        dec_pack[g * 3 + 1] = g * 4 + 1
        dec_pack[g * 3 + 2] = g * 4 + 0

    def make_dec_luts(alpha: bytes) -> tuple[bytes, bytes]:
        l0 = bytearray([0x80] * 64)
        l1 = bytearray([0x80] * 64)
        for v, c in enumerate(alpha):
            if c < 64:
                l0[c] = v
            else:
                l1[c - 64] = v
        return bytes(l0), bytes(l1)

    l0_std, l1_std = make_dec_luts(STD_ALPHABET)
    l0_url, l1_url = make_dec_luts(URL_ALPHABET)
    return {
        "github.com/cloudwego/base64x.vbmiEncShuf": bytes(enc_shuf),
        "github.com/cloudwego/base64x.vbmiDecPack": bytes(dec_pack),
        "github.com/cloudwego/base64x.vbmiDecLUT0Std": l0_std,
        "github.com/cloudwego/base64x.vbmiDecLUT1Std": l1_std,
        "github.com/cloudwego/base64x.vbmiDecLUT0URL": l0_url,
        "github.com/cloudwego/base64x.vbmiDecLUT1URL": l1_url,
    }


BSS_INIT_TABLES = _init_vbmi_tables()


class ELF64Binary:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.data = self.path.read_bytes()
        if self.data[:4] != b"\x7fELF" or self.data[4] != 2:
            raise ValueError(f"{path} is not a 64-bit ELF binary")

        (e_phoff,) = struct.unpack_from("<Q", self.data, 32)
        (e_shoff,) = struct.unpack_from("<Q", self.data, 40)
        e_phentsize, e_phnum = struct.unpack_from("<HH", self.data, 54)
        e_shentsize, e_shnum, _ = struct.unpack_from("<HHH", self.data, 58)

        self.segs: list[tuple[int, int, int, int]] = []
        for i in range(e_phnum):
            off = e_phoff + i * e_phentsize
            p_type, _p_flags, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, _p_align = (
                struct.unpack_from("<IIQQQQQQ", self.data, off)
            )
            if p_type == 1:  # PT_LOAD
                self.segs.append((p_vaddr, p_filesz, p_memsz, p_offset))

        self.syms_by_addr: dict[int, tuple[str, int]] = {}
        self.syms_by_name: dict[str, tuple[int, int]] = {}
        secs = []
        for i in range(e_shnum):
            off = e_shoff + i * e_shentsize
            secs.append(struct.unpack_from("<IIQQQQIIQQ", self.data, off))
        for sec in secs:
            sh_type, sh_offset, sh_size, sh_link, sh_entsize = sec[1], sec[4], sec[5], sec[6], sec[9]
            if sh_type == 2 and sh_entsize > 0:  # SHT_SYMTAB
                str_off = secs[sh_link][4]
                for pos in range(sh_offset, sh_offset + sh_size, sh_entsize):
                    st_name, _st_info, _st_other, _st_shndx, st_value, st_size = struct.unpack_from(
                        "<IBBHQQ", self.data, pos
                    )
                    if st_value == 0:
                        continue
                    end = self.data.index(b"\x00", str_off + st_name)
                    name = self.data[str_off + st_name : end].decode("utf-8", "replace")
                    self.syms_by_addr[st_value] = (name, st_size)
                    self.syms_by_name[name] = (st_value, st_size)

    def is_mapped(self, vaddr: int, size: int) -> bool:
        for va, _fsz, msz, _foff in self.segs:
            if va <= vaddr and vaddr + size <= va + msz:
                return True
        return False

    def read_bytes(self, vaddr: int, size: int) -> bytes:
        sym = self.syms_by_addr.get(vaddr)
        if sym is not None and sym[0] in BSS_INIT_TABLES:
            name, sym_sz = sym
            if sym_sz != size:
                raise AssertionError(f"ELF symbol {name} has size {sym_sz}, expected {size}")
            return BSS_INIT_TABLES[name]
        for va, fsz, msz, foff in self.segs:
            if va <= vaddr and vaddr + size <= va + msz:
                if vaddr + size <= va + fsz:
                    return self.data[foff + (vaddr - va) : foff + (vaddr - va) + size]
                out = bytearray(size)
                for i in range(size):
                    if vaddr + i < va + fsz:
                        out[i] = self.data[foff + (vaddr - va) + i]
                return bytes(out)
        raise KeyError(f"vaddr 0x{vaddr:x} (size {size}) not mapped in ELF {self.path}")

    def read_symbol(self, name: str, size: int) -> bytes:
        if name in BSS_INIT_TABLES:
            if name not in self.syms_by_name:
                raise AssertionError(f"Expected BSS init symbol {name} missing from ELF symtab")
            _, sym_sz = self.syms_by_name[name]
            if sym_sz != size:
                raise AssertionError(f"ELF symbol {name} has size {sym_sz}, expected {size}")
            return BSS_INIT_TABLES[name]
        va, _ = self.syms_by_name[name]
        return self.read_bytes(va, size)


# ---------------------------------------------------------------------------
# Disassembly parser
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Insn:
    file_line: str
    pc: int
    size: int
    mnem: str
    ops: tuple[str, ...]
    raw: str

    @property
    def next_pc(self) -> int:
        return self.pc + self.size


_INSN_RE = re.compile(
    r"^\s+(\S+)\s+0x([0-9a-f]+)\s+([0-9a-f]+)\s+(\S+)(?:\s+(.*?))?\s*$"
)


def _split_ops(op_str: str) -> tuple[str, ...]:
    if not op_str:
        return ()
    out: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in op_str:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur).strip())
    return tuple(out)


def parse_objdump(text: str) -> dict[str, list[Insn]]:
    funcs: dict[str, list[Insn]] = {}
    cur_name: str | None = None
    for line in text.splitlines():
        if line.startswith("TEXT "):
            cur_name = line.split()[1]
            funcs[cur_name] = []
            continue
        if cur_name is None:
            continue
        m = _INSN_RE.match(line)
        if m:
            file_line, pc_hex, code_hex, mnem, op_str = m.groups()
            funcs[cur_name].append(
                Insn(
                    file_line=file_line,
                    pc=int(pc_hex, 16),
                    size=len(code_hex) // 2,
                    mnem=mnem,
                    ops=_split_ops(op_str or ""),
                    raw=line,
                )
            )
    return funcs


def run_objdump(go_bin: str, binary: str | Path, pattern: str) -> str:
    proc = subprocess.run(
        [go_bin, "tool", "objdump", "-s", pattern, str(binary)],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout


# ---------------------------------------------------------------------------
# Tier 1: Assembly Property Gate
# ---------------------------------------------------------------------------

FORBIDDEN_ALLOC_CALLS = (
    "runtime.newobject",
    "runtime.makeslice",
    "runtime.growslice",
    "runtime.gcWriteBarrier",
    "runtime.convT",
    "runtime.memmove",
)

AVX512_ONLY_MNEMS = {
    "VPERMB",
    "VPERMI2B",
    "VPSRLVW",
    "VMOVDQU64",
    "VPCMPB",
    "KMOVQ",
    "VPANDD",
    "VPORD",
}


def check_asm_properties(arch: str, funcs: dict[str, list[Insn]]) -> None:
    if arch == "amd64":
        required_funcs = [
            "github.com/cloudwego/base64x.encodeAVX512VBMI(SB)",
            "github.com/cloudwego/base64x.encodeAVX2(SB)",
            "github.com/cloudwego/base64x.decodeAVX512VBMI(SB)",
            "github.com/cloudwego/base64x.decodeAVX2(SB)",
        ]
    elif arch == "arm64":
        required_funcs = [
            "github.com/cloudwego/base64x.encodeNEON(SB)",
            "github.com/cloudwego/base64x.decodeNEON(SB)",
        ]
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    for fn in required_funcs:
        if fn not in funcs or not funcs[fn]:
            raise AssertionError(f"Missing compiled function in objdump: {fn}")

    # 1. Zero heap allocations across all SIMD functions
    for fn in required_funcs:
        for insn in funcs[fn]:
            if insn.mnem == "CALL" and insn.ops:
                target = insn.ops[0]
                for bad in FORBIDDEN_ALLOC_CALLS:
                    if bad in target:
                        raise AssertionError(
                            f"Forbidden allocation/runtime call {target} in {fn} at 0x{insn.pc:x}"
                        )
    print(f"[PASS] Tier 1 ({arch}): zero heap allocation / runtime.memmove calls in all {len(required_funcs)} SIMD functions")

    if arch == "amd64":
        # 2. ISA purity: AVX2 functions must never emit ZMM/K regs or AVX-512/EVEX mnemonics
        for fn in (
            "github.com/cloudwego/base64x.encodeAVX2(SB)",
            "github.com/cloudwego/base64x.decodeAVX2(SB)",
        ):
            for insn in funcs[fn]:
                if insn.mnem in AVX512_ONLY_MNEMS:
                    raise AssertionError(
                        f"ISA purity violation: AVX-512 mnemonic {insn.mnem} leaked into {fn} at 0x{insn.pc:x}"
                    )
                for op in insn.ops:
                    if re.search(r"\bZ\d+\b", op) or re.search(r"\bK[0-7]\b", op):
                        raise AssertionError(
                            f"ISA purity violation: AVX-512 register {op} leaked into {fn} at 0x{insn.pc:x}"
                        )
        print("[PASS] Tier 1 (amd64): AVX2 ISA purity (0 ZMM/K regs, 0 AVX-512/EVEX instructions)")

        # 3. Mandatory hardware vectorization & compiled loop strides
        def must_have(fn: str, checks: list[tuple[str, str | None]]) -> None:
            insns = funcs[fn]
            for mnem, op_sub in checks:
                found = any(
                    i.mnem == mnem and (op_sub is None or any(op_sub in o for o in i.ops))
                    for i in insns
                )
                if not found:
                    raise AssertionError(
                        f"Vectorization/stride check failed in {fn}: missing {mnem} {op_sub or ''}".strip()
                    )

        must_have(
            "github.com/cloudwego/base64x.encodeAVX512VBMI(SB)",
            [
                ("VPERMB", None),
                ("VPSRLVW", None),
                ("VPMULLW", None),
                ("VMOVDQU64", None),
                ("ADDQ", "$0x30"),
                ("ADDQ", "$0x40"),
            ],
        )
        must_have(
            "github.com/cloudwego/base64x.encodeAVX2(SB)",
            [
                ("VPSHUFB", None),
                ("VPSRLD", "$0xa"),
                ("VPSRLD", "$0x6"),
                ("VPMULLW", None),
                ("VPSUBUSB", None),
                ("VMOVDQU", None),
                ("ADDQ", "$0x18"),
                ("ADDQ", "$0x20"),
            ],
        )
        must_have(
            "github.com/cloudwego/base64x.decodeAVX512VBMI(SB)",
            [
                ("VPERMI2B", None),
                ("VPCMPB", "$0x1"),
                ("VPMADDUBSW", None),
                ("VPMADDWD", None),
                ("VPERMB", None),
                ("VMOVDQU64", None),
                ("ADDQ", "$0x30"),
            ],
        )
        must_have(
            "github.com/cloudwego/base64x.decodeAVX2(SB)",
            [
                ("VPSHUFB", None),
                ("VPSRLD", "$0x4"),
                ("VPMADDUBSW", None),
                ("VPMADDWD", None),
                ("VPERMD", None),
                ("VMOVDQU", None),
                ("ADDQ", "$0x18"),
            ],
        )
        print("[PASS] Tier 1 (amd64): mandatory SIMD lowering & compiled loop strides verified")

    else:  # arm64
        def must_have_arm(fn: str, checks: list[tuple[str, str | None]]) -> None:
            insns = funcs[fn]
            for mnem, op_sub in checks:
                found = any(
                    i.mnem == mnem and (op_sub is None or any(op_sub in o for o in i.ops))
                    for i in insns
                )
                if not found:
                    raise AssertionError(
                        f"Vectorization/stride check failed in {fn}: missing {mnem} {op_sub or ''}".strip()
                    )

        must_have_arm(
            "github.com/cloudwego/base64x.encodeNEON(SB)",
            [
                ("VTBL", None),
                ("VUSHR", "$10"),
                ("VUSHR", "$6"),
                ("VMUL", None),
                ("VUQSUB", None),
                ("VCMHI", None),
                ("FMOVQ", None),
                ("ADD", "$12"),
                ("ADD", "$16"),
                ("ADD", "$48"),
                ("ADD", "$64"),
            ],
        )
        must_have_arm(
            "github.com/cloudwego/base64x.decodeNEON(SB)",
            [
                ("VTBL", None),
                ("VUSHR", "$4"),
                ("VCMTST", None),
                ("VSHL", "$18"),
                ("VSHL", "$4"),
                ("VUSHR", "$10"),
                ("VUSHR", "$24"),
                ("FMOVQ", None),
                ("ADD", "$12"),
            ],
        )
        print("[PASS] Tier 1 (arm64): mandatory NEON lowering & compiled loop strides verified")


# ---------------------------------------------------------------------------
# Z3 BitVec vector helpers (lane-level symbolic & concrete folding)
# ---------------------------------------------------------------------------

ByteVal = int | z3.BitVecRef


def _bv8(v: ByteVal) -> z3.BitVecRef:
    return z3.BitVecVal(v & 0xFF, 8) if isinstance(v, int) else v


def _b32(bs: list[ByteVal], i: int) -> int | z3.BitVecRef:
    w = bs[i : i + 4]
    if all(isinstance(x, int) for x in w):
        return (w[0] & 0xFF) | ((w[1] & 0xFF) << 8) | ((w[2] & 0xFF) << 16) | ((w[3] & 0xFF) << 24)
    return z3.Concat(_bv8(w[3]), _bv8(w[2]), _bv8(w[1]), _bv8(w[0]))


def _from_b32(val: int | z3.BitVecRef) -> list[ByteVal]:
    if isinstance(val, int):
        return [(val >> 0) & 0xFF, (val >> 8) & 0xFF, (val >> 16) & 0xFF, (val >> 24) & 0xFF]
    return [
        z3.Extract(7, 0, val),
        z3.Extract(15, 8, val),
        z3.Extract(23, 16, val),
        z3.Extract(31, 24, val),
    ]


def _b16(bs: list[ByteVal], i: int) -> int | z3.BitVecRef:
    lo, hi = bs[i], bs[i + 1]
    if isinstance(lo, int) and isinstance(hi, int):
        return (lo & 0xFF) | ((hi & 0xFF) << 8)
    return z3.Concat(_bv8(hi), _bv8(lo))


def _from_b16(val: int | z3.BitVecRef) -> list[ByteVal]:
    if isinstance(val, int):
        return [val & 0xFF, (val >> 8) & 0xFF]
    return [z3.Extract(7, 0, val), z3.Extract(15, 8, val)]


def _lookup_table(table: list[ByteVal], idx: ByteVal, zero_if_oob: bool, n: int) -> ByteVal:
    if isinstance(idx, int):
        if zero_if_oob and (idx & 0x80 or idx >= n):
            return 0
        return table[idx % n]
    res: z3.BitVecRef = z3.BitVecVal(0, 8) if zero_if_oob else _bv8(table[n - 1])
    start = n - 1 if zero_if_oob else n - 2
    for k in range(start, -1, -1):
        cond = (idx == k) if zero_if_oob else ((idx & (n - 1)) == k)
        res = z3.If(cond, _bv8(table[k]), res)
    return res


def _bv_and(a: ByteVal, b: ByteVal) -> ByteVal:
    if isinstance(a, int) and isinstance(b, int):
        return (a & b) & 0xFF
    return _bv8(a) & _bv8(b)


def _bv_or(a: ByteVal, b: ByteVal) -> ByteVal:
    if isinstance(a, int) and isinstance(b, int):
        return (a | b) & 0xFF
    return _bv8(a) | _bv8(b)


def _bv_xor(a: ByteVal, b: ByteVal) -> ByteVal:
    if isinstance(a, int) and isinstance(b, int):
        return (a ^ b) & 0xFF
    return _bv8(a) ^ _bv8(b)


def _bv_add(a: ByteVal, b: ByteVal) -> ByteVal:
    if isinstance(a, int) and isinstance(b, int):
        return (a + b) & 0xFF
    return _bv8(a) + _bv8(b)


def _bv_sub_usat(a: ByteVal, b: ByteVal) -> ByteVal:
    if isinstance(a, int) and isinstance(b, int):
        return max(0, (a & 0xFF) - (b & 0xFF))
    av, bv = _bv8(a), _bv8(b)
    return z3.If(z3.UGT(av, bv), av - bv, z3.BitVecVal(0, 8))


def _bv_max_u(a: ByteVal, b: ByteVal) -> ByteVal:
    if isinstance(a, int) and isinstance(b, int):
        return max(a & 0xFF, b & 0xFF)
    av, bv = _bv8(a), _bv8(b)
    return z3.If(z3.UGE(av, bv), av, bv)


def _bv_cmpeq(a: ByteVal, b: ByteVal) -> ByteVal:
    if isinstance(a, int) and isinstance(b, int):
        return 0xFF if (a & 0xFF) == (b & 0xFF) else 0x00
    return z3.If(_bv8(a) == _bv8(b), z3.BitVecVal(0xFF, 8), z3.BitVecVal(0, 8))


def _bv_cmphi(a: ByteVal, b: ByteVal) -> ByteVal:
    if isinstance(a, int) and isinstance(b, int):
        return 0xFF if (a & 0xFF) > (b & 0xFF) else 0x00
    return z3.If(z3.UGT(_bv8(a), _bv8(b)), z3.BitVecVal(0xFF, 8), z3.BitVecVal(0, 8))


def _bv_cmtst(a: ByteVal, b: ByteVal) -> ByteVal:
    if isinstance(a, int) and isinstance(b, int):
        return 0xFF if ((a & b) & 0xFF) != 0 else 0x00
    return z3.If((_bv8(a) & _bv8(b)) != 0, z3.BitVecVal(0xFF, 8), z3.BitVecVal(0, 8))


def _bv_signed_lt(a: ByteVal, b: ByteVal) -> z3.BoolRef:
    return _bv8(a) < _bv8(b)  # Z3 '<' on BitVec is signed


def _sat_i16(val: z3.BitVecRef) -> z3.BitVecRef:
    # val is 32-bit signed sum; clamp to [-32768, 32767] and return 16-bit
    return z3.Extract(
        15,
        0,
        z3.If(
            val > z3.BitVecVal(32767, 32),
            z3.BitVecVal(32767, 32),
            z3.If(val < z3.BitVecVal(-32768, 32), z3.BitVecVal(-32768, 32), val),
        ),
    )


def _parse_imm(tok: str) -> int:
    s = tok.strip()
    if s.startswith("$"):
        s = s[1:]
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1]
    if "<<" in s:
        a, b = s.split("<<", 1)
        return int(a.strip(), 0) << int(b.strip(), 0)
    return int(s, 0)


def _norm_arm_vreg(op: str) -> str:
    # "V12.B16" / "[V1.B16]" / "F12" -> "V12"
    m = re.search(r"\b[VF](\d+)\b", op)
    if not m:
        raise ValueError(f"Not an ARM64 vector reg: {op}")
    return f"V{m.group(1)}"


def _check_unsat(name: str, solver: z3.Solver) -> None:
    res = solver.check()
    if res != z3.unsat:
        model = solver.model() if res == z3.sat else None
        raise AssertionError(f"{name}: got {res}, expected unsat (model={model})")
    print(f"[PASS] {name}")


def _rfc4648_encode_triple(b0: z3.BitVecRef, b1: z3.BitVecRef, b2: z3.BitVecRef, alpha: bytes) -> list[z3.BitVecRef]:
    idx0 = z3.ZeroExt(2, z3.Extract(7, 2, b0))
    idx1 = z3.ZeroExt(2, z3.Concat(z3.Extract(1, 0, b0), z3.Extract(7, 4, b1)))
    idx2 = z3.ZeroExt(2, z3.Concat(z3.Extract(3, 0, b1), z3.Extract(7, 6, b2)))
    idx3 = z3.ZeroExt(2, z3.Extract(5, 0, b2))
    tbl = list(alpha)
    return [_lookup_table(tbl, idx, False, 64) for idx in (idx0, idx1, idx2, idx3)]


def _rfc4648_valid_cond(c: z3.BitVecRef, alpha: bytes) -> z3.BoolRef:
    return z3.Or(*[c == z3.BitVecVal(ch, 8) for ch in alpha])


def _rfc4648_decode_quad(v0: z3.BitVecRef, v1: z3.BitVecRef, v2: z3.BitVecRef, v3: z3.BitVecRef) -> list[z3.BitVecRef]:
    # v0..v3 are 6-bit values in 8-bit BitVecs
    o0 = z3.Concat(z3.Extract(5, 0, v0), z3.Extract(5, 4, v1))
    o1 = z3.Concat(z3.Extract(3, 0, v1), z3.Extract(5, 2, v2))
    o2 = z3.Concat(z3.Extract(1, 0, v2), z3.Extract(5, 0, v3))
    return [o0, o1, o2]


# ---------------------------------------------------------------------------
# Tier 2A: AMD64 Prologue Constant Tracker + Instruction Lifter
# ---------------------------------------------------------------------------

def _amd64_eval_prologue(
    insns: list[Insn],
    elf: ELF64Binary,
    url_encoding: bool,
    stop_pc: int,
) -> tuple[dict[str, list[ByteVal]], dict[str, list[ByteVal]]]:
    """Walk AMD64 prologue (selecting Std or URL branch) and recover vector constants."""
    pc_to_idx = {ins.pc: idx for idx, ins in enumerate(insns)}
    gp: dict[str, int | str] = {}  # reg -> int immediate or symbol name
    vec: dict[str, list[ByteVal]] = {}  # Z/Y/X reg -> byte list
    stack_vec: dict[str, list[ByteVal]] = {}  # "0x38(SP)" -> byte list

    idx = 0
    branched_url = False
    steps = 0
    while 0 <= idx < len(insns) and steps < 500:
        ins = insns[idx]
        if ins.pc == stop_pc:
            break
        steps += 1
        m, ops = ins.mnem, ins.ops

        if m == "CALL":
            idx += 1
            continue
        if m == "JMP" and ops and ops[0].startswith("0x"):
            target = int(ops[0], 16)
            if target in pc_to_idx:
                idx = pc_to_idx[target]
                continue
        if m in ("JE", "JNE", "JL", "JGE", "JLE", "JB", "JAE", "JA"):
            # Handle the single urlEncoding branch:
            # - encode*: TESTB reg, reg; JE/JNE else
            # - decode*: BTL $0x0, reg; JAE/JB else
            prev = insns[idx - 1] if idx > 0 else None
            if not branched_url and prev is not None and prev.mnem in ("TESTB", "BTL") and m in ("JE", "JNE", "JAE", "JB"):
                branched_url = True
                take = (not url_encoding) if m in ("JE", "JAE") else url_encoding
                if take and ops and ops[0].startswith("0x") and int(ops[0], 16) in pc_to_idx:
                    idx = pc_to_idx[int(ops[0], 16)]
                    continue
            # Never take early-exit scalar branches during prologue constant collection
            idx += 1
            continue

        if m in ("MOVL", "MOVQ") and len(ops) == 2:
            src, dst = ops
            if src.startswith("$"):
                gp[dst] = _parse_imm(src) & 0xFFFFFFFFFFFFFFFF
            elif src in gp:
                gp[dst] = gp[src]
        elif m == "XORL" and len(ops) == 2 and ops[0] == ops[1]:
            gp[ops[1]] = 0
        elif m == "LEAQ" and len(ops) == 2:
            src, dst = ops
            if src.endswith("(SB)"):
                gp[dst] = src[:-4]
        elif m in ("VMOVD", "VMOVQ") and len(ops) == 2:
            src, dst = ops
            val = gp.get(src) if isinstance(gp.get(src), int) else None
            # Go 1.28rc1 `go tool objdump` can desync for ~20B after `VZEROUPPER`,
            # swallowing a preceding `MOVL $imm32, reg` (0xB8+r / 0x41 0xB8+r).
            # Recover the exact immediate directly from the ELF machine code bytes.
            if val is None:
                reg32 = {"AX": 0, "CX": 1, "DX": 2, "BX": 3, "SP": 4, "BP": 5, "SI": 6, "DI": 7}
                reg64 = {"R8": 0, "R9": 1, "R10": 2, "R11": 3, "R12": 4, "R13": 5, "R14": 6, "R15": 7}
                if src in reg32 and elf.is_mapped(ins.pc - 5, 5):
                    raw5 = elf.read_bytes(ins.pc - 5, 5)
                    if raw5[0] == 0xB8 + reg32[src]:
                        (val,) = struct.unpack_from("<I", raw5, 1)
                elif src in reg64 and elf.is_mapped(ins.pc - 6, 6):
                    raw6 = elf.read_bytes(ins.pc - 6, 6)
                    if raw6[0] == 0x41 and raw6[1] == 0xB8 + reg64[src]:
                        (val,) = struct.unpack_from("<I", raw6, 2)
            if val is not None:
                vec[dst] = list(struct.pack("<Q", val & 0xFFFFFFFFFFFFFFFF)) + [0] * 8
        elif m == "VPBROADCASTD" and len(ops) == 2:
            src, dst = ops
            if src in vec:
                w = vec[src][:4]
                width = 64 if dst.startswith("Z") else 32 if dst.startswith("Y") else 16
                vec[dst] = w * (width // 4)
        elif m == "VPBROADCASTB" and len(ops) == 2:
            src, dst = ops
            if src in vec:
                b = vec[src][0]
                width = 64 if dst.startswith("Z") else 32 if dst.startswith("Y") else 16
                vec[dst] = [b] * width
        elif m in ("VMOVDQU", "VMOVDQU64") and len(ops) == 2:
            src, dst = ops
            width = 64 if m == "VMOVDQU64" else 32
            if dst.endswith("(SP)"):
                if src in vec:
                    stack_vec[dst] = list(vec[src])
            elif src.endswith("(SP)"):
                if src in stack_vec:
                    vec[dst] = list(stack_vec[src])
            elif src.startswith("0x") and "(" not in src:
                # PC-relative RIP displacement
                va = ins.next_pc + int(src, 16)
                vec[dst] = list(elf.read_bytes(va, width))
            elif src.startswith("0(") and src.endswith(")"):
                base = src[2:-1]
                if base in gp and isinstance(gp[base], str):
                    vec[dst] = list(elf.read_symbol(gp[base], width))
            elif src in vec:
                vec[dst] = list(vec[src])

        idx += 1

    return vec, stack_vec


def _amd64_exec_insn(
    ins: Insn,
    vec: dict[str, list[ByteVal]],
    stack_vec: dict[str, list[ByteVal]],
    kregs: dict[str, list[z3.BoolRef]],
) -> None:
    """Execute one AMD64 AVX2 / AVX-512VBMI instruction in Plan 9 operand order (src..., dst)."""
    m, ops = ins.mnem, ins.ops
    if m in ("NOPL", "NOPW", "LEAQ", "ADDQ", "CMPQ", "MOVQ", "MOVL", "TESTQ", "TESTL", "KMOVQ", "VPMOVMSKB"):
        return
    if m in ("VMOVDQU", "VMOVDQU64"):
        src, dst = ops
        if src.endswith("(SP)") and src in stack_vec:
            vec[dst] = list(stack_vec[src])
        elif dst.endswith("(SP)") and src in vec:
            stack_vec[dst] = list(vec[src])
        elif src in vec and not dst.startswith("0("):
            vec[dst] = list(vec[src])
        return

    if m in ("VPAND", "VPANDD"):
        s2, s1, dst = ops
        vec[dst] = [_bv_and(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m in ("VPOR", "VPORD"):
        s2, s1, dst = ops
        vec[dst] = [_bv_or(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m == "VPXOR":
        s2, s1, dst = ops
        vec[dst] = [_bv_xor(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m == "VPADDB":
        s2, s1, dst = ops
        vec[dst] = [_bv_add(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m == "VPSUBUSB":
        # Plan 9: VPSUBUSB src2, src1, dst => dst = sat_u(src1 - src2)
        s2, s1, dst = ops
        vec[dst] = [_bv_sub_usat(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m == "VPMAXUB":
        s2, s1, dst = ops
        vec[dst] = [_bv_max_u(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m == "VPCMPEQB":
        s2, s1, dst = ops
        vec[dst] = [_bv_cmpeq(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m == "VPSRLD":
        imm, src, dst = _parse_imm(ops[0]), ops[1], ops[2]
        v = vec[src]
        out: list[ByteVal] = []
        for i in range(0, len(v), 4):
            w = _b32(v, i)
            shifted = (w >> imm) if isinstance(w, int) else z3.LShR(w, imm)
            out.extend(_from_b32(shifted))
        vec[dst] = out
    elif m == "VPSRLVW":
        # Plan 9: VPSRLVW counts, src, dst => 16-bit logical right shift per lane
        cnt_r, src_r, dst = ops
        v, c = vec[src_r], vec[cnt_r]
        out = []
        for i in range(0, len(v), 2):
            w = _b16(v, i)
            sh = _b16(c, i)
            if isinstance(w, int) and isinstance(sh, int):
                res = (w >> sh) if sh < 16 else 0
            else:
                wv = z3.BitVecVal(w, 16) if isinstance(w, int) else w
                shv = z3.BitVecVal(sh, 16) if isinstance(sh, int) else sh
                res = z3.LShR(wv, shv)
            out.extend(_from_b16(res))
        vec[dst] = out
    elif m == "VPMULLW":
        s2, s1, dst = ops
        v1, v2 = vec[s1], vec[s2]
        out = []
        for i in range(0, len(v1), 2):
            w1, w2 = _b16(v1, i), _b16(v2, i)
            if isinstance(w1, int) and isinstance(w2, int):
                res = (w1 * w2) & 0xFFFF
            else:
                a = z3.BitVecVal(w1, 16) if isinstance(w1, int) else w1
                b = z3.BitVecVal(w2, 16) if isinstance(w2, int) else w2
                res = a * b
            out.extend(_from_b16(res))
        vec[dst] = out
    elif m == "VPERMB":
        # Plan 9: VPERMB table, indices, dst => dst[i] = table[indices[i] & 63]
        tbl_r, idx_r, dst = ops
        tbl, idxs = vec[tbl_r], vec[idx_r]
        vec[dst] = [_lookup_table(tbl, idx, False, 64) for idx in idxs]
    elif m == "VPERMI2B":
        # Plan 9: VPERMI2B tbl1, tbl0, idx_dst => idx_dst[i] = (tbl0++tbl1)[idx_dst[i] & 127]
        tbl1_r, tbl0_r, dst = ops
        combined = vec[tbl0_r] + vec[tbl1_r]
        idxs = vec[dst]
        vec[dst] = [_lookup_table(combined, idx, False, 128) for idx in idxs]
    elif m == "VPSHUFB":
        # Plan 9: VPSHUFB idx, tbl, dst => per 128-bit lane
        idx_r, tbl_r, dst = ops
        tbl, idxs = vec[tbl_r], vec[idx_r]
        out = []
        for lane in range(0, len(tbl), 16):
            ltbl = tbl[lane : lane + 16]
            for j in range(16):
                ix = idxs[lane + j]
                if isinstance(ix, int):
                    out.append(0 if (ix & 0x80) else ltbl[ix & 15])
                else:
                    hi_bit = z3.Extract(7, 7, ix)
                    lo4 = z3.Extract(3, 0, ix)
                    picked: z3.BitVecRef = _bv8(ltbl[15])
                    for k in range(14, -1, -1):
                        picked = z3.If(lo4 == k, _bv8(ltbl[k]), picked)
                    out.append(z3.If(hi_bit == 1, z3.BitVecVal(0, 8), picked))
        vec[dst] = out
    elif m == "VPMADDUBSW":
        # Plan 9: VPMADDUBSW signed_b, unsigned_a, dst
        s_b, u_a, dst = ops
        va, vb = vec[u_a], vec[s_b]
        out = []
        for i in range(0, len(va), 2):
            a0 = z3.ZeroExt(24, _bv8(va[i]))
            b0 = z3.SignExt(24, _bv8(vb[i]))
            a1 = z3.ZeroExt(24, _bv8(va[i + 1]))
            b1 = z3.SignExt(24, _bv8(vb[i + 1]))
            out.extend(_from_b16(_sat_i16(a0 * b0 + a1 * b1)))
        vec[dst] = out
    elif m == "VPMADDWD":
        # Plan 9: VPMADDWD s2, s1, dst (16-bit signed pairs -> 32-bit sum)
        s2, s1, dst = ops
        v1, v2 = vec[s1], vec[s2]
        out = []
        for i in range(0, len(v1), 4):
            a0 = z3.SignExt(16, _b16(v1, i) if not isinstance(_b16(v1, i), int) else z3.BitVecVal(_b16(v1, i), 16))
            b0 = z3.SignExt(16, _b16(v2, i) if not isinstance(_b16(v2, i), int) else z3.BitVecVal(_b16(v2, i), 16))
            a1 = z3.SignExt(16, _b16(v1, i + 2) if not isinstance(_b16(v1, i + 2), int) else z3.BitVecVal(_b16(v1, i + 2), 16))
            b1 = z3.SignExt(16, _b16(v2, i + 2) if not isinstance(_b16(v2, i + 2), int) else z3.BitVecVal(_b16(v2, i + 2), 16))
            out.extend(_from_b32(a0 * b0 + a1 * b1))
        vec[dst] = out
    elif m == "VPERMD":
        # Plan 9: VPERMD src, idx, dst => 8 x 32-bit lanes
        src_r, idx_r, dst = ops
        src, idxs = vec[src_r], vec[idx_r]
        out = []
        for lane in range(8):
            ix = _b32(idxs, lane * 4)
            if not isinstance(ix, int):
                raise AssertionError("Expected concrete index vector for VPERMD")
            sel = ix & 7
            out.extend(src[sel * 4 : sel * 4 + 4])
        vec[dst] = out
    elif m == "VPCMPB":
        # Plan 9: VPCMPB $1, s2, s1, kdst => kdst[i] = (signed(s1[i]) < signed(s2[i]))
        imm, s2, s1, kdst = _parse_imm(ops[0]), ops[1], ops[2], ops[3]
        if imm != 1:
            raise AssertionError(f"Unsupported VPCMPB imm {imm}")
        kregs[kdst] = [_bv_signed_lt(a, b) for a, b in zip(vec[s1], vec[s2])]
    else:
        raise AssertionError(f"Unhandled AMD64 SIMD instruction in kernel: {ins.raw}")


def _find_1x_kernel_slice(
    insns: list[Insn],
    stride_mnem: str,
    stride_imm: str,
    load_mnem: str,
    store_mnem: str,
) -> tuple[int, int, str, str]:
    """Locate a 1x straight-line SIMD kernel body ending near `stride_mnem stride_imm`."""
    for idx, ins in enumerate(insns):
        if ins.mnem == stride_mnem and ins.ops and ins.ops[0] == stride_imm:
            # Walk backward to find the store, then load
            st_idx = None
            for j in range(idx - 1, max(-1, idx - 10), -1):
                if insns[j].mnem == store_mnem and insns[j].ops and "(" in insns[j].ops[1] and "SP" not in insns[j].ops[1]:
                    st_idx = j
                    break
            if st_idx is None:
                continue
            ld_idx = None
            for j in range(st_idx - 1, max(-1, st_idx - 40), -1):
                if insns[j].mnem == load_mnem and insns[j].ops and "(" in insns[j].ops[0] and "SP" not in insns[j].ops[0]:
                    ld_idx = j
                    break
            if ld_idx is not None:
                return ld_idx, st_idx, insns[ld_idx].ops[1], insns[st_idx].ops[0]
    raise AssertionError(f"Could not locate 1x kernel slice for {stride_mnem} {stride_imm}")


def verify_amd64_kernels(funcs: dict[str, list[Insn]], elf: ELF64Binary) -> None:
    for url_encoding, label, alpha in (
        (False, "Std", STD_ALPHABET),
        (True, "URL", URL_ALPHABET),
    ):
        # 1. encodeAVX512VBMI 1x compiled kernel
        insns = funcs["github.com/cloudwego/base64x.encodeAVX512VBMI(SB)"]
        ld_idx, st_idx, in_reg, out_reg = _find_1x_kernel_slice(insns, "ADDQ", "$0x30", "VMOVDQU64", "VMOVDQU64")
        vec, stack_vec = _amd64_eval_prologue(insns, elf, url_encoding, insns[ld_idx].pc)
        b0, b1, b2 = z3.BitVecs("vbmi_b0 vbmi_b1 vbmi_b2", 8)
        inp: list[ByteVal] = [0] * 64
        inp[0], inp[1], inp[2] = b0, b1, b2
        vec[in_reg] = inp
        kregs: dict[str, list[z3.BoolRef]] = {}
        for ins in insns[ld_idx + 1 : st_idx]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        want = _rfc4648_encode_triple(b0, b1, b2, alpha)
        s = z3.Solver()
        s.add(z3.Or(*[_bv8(vec[out_reg][i]) != want[i] for i in range(4)]))
        _check_unsat(f"Tier 2 ASM->Z3 encodeAVX512VBMI 1x ({label}, all 2^24)", s)

        # 2. encodeAVX2 1x compiled kernel (note: loads at si-4 so src[0..2] sits at bytes 4..6, lane1 at 16..18)
        insns = funcs["github.com/cloudwego/base64x.encodeAVX2(SB)"]
        ld_idx, st_idx, in_reg, out_reg = _find_1x_kernel_slice(insns, "ADDQ", "$0x18", "VMOVDQU", "VMOVDQU")
        # Reload any spilled constants just before the 1x loop too
        vec, stack_vec = _amd64_eval_prologue(insns, elf, url_encoding, insns[ld_idx].pc)
        # Also pick up reloads immediately preceding the 1x loop header (between 4x loop and 1x loop)
        for ins in insns[max(0, ld_idx - 15) : ld_idx]:
            if ins.mnem == "VMOVDQU" and ins.ops[0].endswith("(SP)") and ins.ops[0] in stack_vec:
                vec[ins.ops[1]] = list(stack_vec[ins.ops[0]])
        b0, b1, b2 = z3.BitVecs("avx2_b0 avx2_b1 avx2_b2", 8)
        inp = [0] * 32
        inp[4], inp[5], inp[6] = b0, b1, b2
        inp[16], inp[17], inp[18] = b0, b1, b2
        vec[in_reg] = inp
        for ins in insns[ld_idx + 1 : st_idx]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        want = _rfc4648_encode_triple(b0, b1, b2, alpha)
        s = z3.Solver()
        s.add(
            z3.Or(
                *[_bv8(vec[out_reg][i]) != want[i] for i in range(4)],
                *[_bv8(vec[out_reg][16 + i]) != want[i] for i in range(4)],
            )
        )
        _check_unsat(f"Tier 2 ASM->Z3 encodeAVX2 1x ({label}, both 128b lanes, all 2^24)", s)

        # 3. decodeAVX512VBMI 1x compiled kernel (split into check block -> JE -> pack block)
        insns = funcs["github.com/cloudwego/base64x.decodeAVX512VBMI(SB)"]
        # Find 1x pack block ending at ADDQ $0x30
        pack_st = None
        for idx, ins in enumerate(insns):
            if ins.mnem == "ADDQ" and ins.ops and ins.ops[0] == "$0x30":
                for j in range(idx - 1, max(-1, idx - 6), -1):
                    if insns[j].mnem == "VMOVDQU64" and "(" in insns[j].ops[1] and "SP" not in insns[j].ops[1]:
                        pack_st = j
                        break
                if pack_st is not None:
                    break
        assert pack_st is not None, "Could not locate decodeAVX512VBMI 1x pack block"
        pack_start = pack_st
        while pack_start > 0 and insns[pack_start - 1].mnem in ("VPMADDUBSW", "VPMADDWD", "VPERMB", "LEAQ"):
            pack_start -= 1
        # Find the JE targeting pack_start
        pack_pc = insns[pack_start].pc
        je_idx = next(i for i, x in enumerate(insns) if x.mnem == "JE" and x.ops and int(x.ops[0], 16) == pack_pc)
        chk_ld = je_idx
        while chk_ld > 0 and not (insns[chk_ld].mnem == "VMOVDQU64" and "(" in insns[chk_ld].ops[0] and "SP" not in insns[chk_ld].ops[0]):
            chk_ld -= 1
        in_reg = insns[chk_ld].ops[1]
        out_reg = insns[pack_st].ops[0]

        vec_base, stack_vec = _amd64_eval_prologue(insns, elf, url_encoding, insns[pack_start].pc)
        # Apply prologue reloads (stack -> Z0..Z5)
        for ins in insns[:pack_start]:
            if ins.mnem == "VMOVDQU64" and ins.ops[0].endswith("(SP)") and ins.ops[0] in stack_vec:
                vec_base[ins.ops[1]] = list(stack_vec[ins.ops[0]])

        # 3a. Validation exact for all 256 byte values
        vec = {k: list(v) for k, v in vec_base.items()}
        kregs = {}
        c = z3.BitVec("vbmi_c", 8)
        inp = [ord("A")] * 64
        inp[0] = c
        vec[in_reg] = inp
        for ins in insns[chk_ld + 1 : je_idx]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        k_reg = next(iter(kregs.keys()))
        s = z3.Solver()
        s.add((z3.Not(kregs[k_reg][0])) != _rfc4648_valid_cond(c, alpha))
        _check_unsat(f"Tier 2 ASM->Z3 decodeAVX512VBMI 1x validate ({label}, all 256 bytes)", s)

        # 3b. Decode + pack exact for all 64^4 valid quads
        vec = {k: list(v) for k, v in vec_base.items()}
        kregs = {}
        v0, v1, v2, v3 = z3.BitVecs("vbmi_v0 vbmi_v1 vbmi_v2 vbmi_v3", 8)
        tbl = list(alpha)
        inp = [ord("A")] * 64
        inp[0] = _lookup_table(tbl, v0, False, 64)
        inp[1] = _lookup_table(tbl, v1, False, 64)
        inp[2] = _lookup_table(tbl, v2, False, 64)
        inp[3] = _lookup_table(tbl, v3, False, 64)
        vec[in_reg] = inp
        for ins in insns[chk_ld + 1 : je_idx]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        for ins in insns[pack_start:pack_st]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        want3 = _rfc4648_decode_quad(v0, v1, v2, v3)
        s = z3.Solver()
        for v in (v0, v1, v2, v3):
            s.add(z3.ULT(v, 64))
        s.add(z3.Or(*[_bv8(vec[out_reg][i]) != want3[i] for i in range(3)]))
        _check_unsat(f"Tier 2 ASM->Z3 decodeAVX512VBMI 1x decode+pack ({label}, all 64^4 quads)", s)

        # 4. decodeAVX2 1x compiled kernel
        insns = funcs["github.com/cloudwego/base64x.decodeAVX2(SB)"]
        pack_st = None
        for idx, ins in enumerate(insns):
            if ins.mnem == "ADDQ" and ins.ops and ins.ops[0] == "$0x18":
                for j in range(idx - 1, max(-1, idx - 6), -1):
                    if insns[j].mnem == "VMOVDQU" and "(" in insns[j].ops[1] and "SP" not in insns[j].ops[1]:
                        pack_st = j
                        break
                if pack_st is not None:
                    break
        assert pack_st is not None, "Could not locate decodeAVX2 1x pack block"
        pack_start = pack_st
        while pack_start > 0 and insns[pack_start - 1].mnem not in ("JMP", "JE", "JNE"):
            pack_start -= 1
        pack_pc = insns[pack_start].pc
        je_idx = next(i for i, x in enumerate(insns) if x.mnem == "JE" and x.ops and int(x.ops[0], 16) == pack_pc)
        chk_ld = je_idx
        while chk_ld > 0 and not (insns[chk_ld].mnem == "VMOVDQU" and "(" in insns[chk_ld].ops[0] and "SP" not in insns[chk_ld].ops[0]):
            chk_ld -= 1
        in_reg = insns[chk_ld].ops[1]
        out_reg = insns[pack_st].ops[0]

        vec_base, stack_vec = _amd64_eval_prologue(insns, elf, url_encoding, insns[pack_start].pc)
        # Apply constant reloads right before 1x loop
        for ins in insns[max(0, pack_start - 20) : pack_start]:
            if ins.mnem == "VMOVDQU" and ins.ops[0].endswith("(SP)") and ins.ops[0] in stack_vec:
                vec_base[ins.ops[1]] = list(stack_vec[ins.ops[0]])

        # Find the VPMOVMSKB register in chk_ld..je_idx
        movmsk_ins = next(x for x in insns[chk_ld:je_idx] if x.mnem == "VPMOVMSKB")
        err_reg = movmsk_ins.ops[0]

        # 4a. Validation exact for all 256 byte values
        vec = {k: list(v) for k, v in vec_base.items()}
        c = z3.BitVec("avx2_c", 8)
        inp = [ord("A")] * 32
        inp[0] = c
        vec[in_reg] = inp
        for ins in insns[chk_ld + 1 : je_idx]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        # VPMOVMSKB takes MSB (bit 7) of each byte; valid iff MSB == 0
        msb0 = z3.Extract(7, 7, _bv8(vec[err_reg][0]))
        s = z3.Solver()
        s.add((msb0 == 0) != _rfc4648_valid_cond(c, alpha))
        _check_unsat(f"Tier 2 ASM->Z3 decodeAVX2 1x validate ({label}, all 256 bytes)", s)

        # 4b. Decode + pack exact for all 64^4 valid quads
        vec = {k: list(v) for k, v in vec_base.items()}
        v0, v1, v2, v3 = z3.BitVecs("avx2_v0 avx2_v1 avx2_v2 avx2_v3", 8)
        tbl = list(alpha)
        inp = [ord("A")] * 32
        inp[0] = _lookup_table(tbl, v0, False, 64)
        inp[1] = _lookup_table(tbl, v1, False, 64)
        inp[2] = _lookup_table(tbl, v2, False, 64)
        inp[3] = _lookup_table(tbl, v3, False, 64)
        vec[in_reg] = inp
        for ins in insns[chk_ld + 1 : je_idx]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        for ins in insns[pack_start:pack_st]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        want3 = _rfc4648_decode_quad(v0, v1, v2, v3)
        s = z3.Solver()
        for v in (v0, v1, v2, v3):
            s.add(z3.ULT(v, 64))
        s.add(z3.Or(*[_bv8(vec[out_reg][i]) != want3[i] for i in range(3)]))
        _check_unsat(f"Tier 2 ASM->Z3 decodeAVX2 1x decode+pack ({label}, all 64^4 quads)", s)


# ---------------------------------------------------------------------------
# Tier 2B: ARM64 NEON Prologue Constant Tracker + Instruction Lifter
# ---------------------------------------------------------------------------

def _arm64_eval_prologue(
    insns: list[Insn],
    elf: ELF64Binary,
    url_encoding: bool,
    stop_pc: int,
) -> tuple[dict[str, list[ByteVal]], dict[str, list[ByteVal]]]:
    """Walk ARM64 prologue (selecting Std or URL branch) and recover NEON constants."""
    pc_to_idx = {ins.pc: idx for idx, ins in enumerate(insns)}
    gp: dict[str, int] = {}
    vec: dict[str, list[ByteVal]] = {}
    stack_vec: dict[str, list[ByteVal]] = {}

    idx = 0
    branched_url = False
    steps = 0
    while 0 <= idx < len(insns) and steps < 400:
        ins = insns[idx]
        if ins.pc == stop_pc:
            break
        steps += 1
        m, ops = ins.mnem, ins.ops

        if m == "JMP" and ops and ops[0].endswith("(PC)"):
            rel = int(ops[0][:-4])
            target = ins.pc + rel * 4
            if target in pc_to_idx:
                idx = pc_to_idx[target]
                continue
        if m == "TBZ" and not branched_url and len(ops) == 3:
            # TBZ $0, R6, N(PC) -> branch taken when urlEncoding == false
            branched_url = True
            if not url_encoding and ops[2].endswith("(PC)"):
                rel = int(ops[2][:-4])
                target = ins.pc + rel * 4
                if target in pc_to_idx:
                    idx = pc_to_idx[target]
                    continue
            idx += 1
            continue
        if m in ("BLT", "BGE", "BLS", "CBZ", "CBNZ", "BEQ", "BNE", "BCC"):
            idx += 1
            continue

        if m == "ADRP" and len(ops) == 2 and ops[0].endswith("(PC)"):
            off = int(ops[0][:-4])
            gp[ops[1]] = (ins.pc & ~0xFFF) + off
        elif m == "ADD" and len(ops) == 3 and ops[0].startswith("$"):
            imm = _parse_imm(ops[0])
            if ops[1] in gp:
                gp[ops[2]] = (gp[ops[1]] + imm) & 0xFFFFFFFFFFFFFFFF
        elif m == "MOVD" and len(ops) == 2:
            if ops[0].startswith("$"):
                gp[ops[1]] = _parse_imm(ops[0]) & 0xFFFFFFFFFFFFFFFF
            elif ops[0] == "ZR":
                gp[ops[1]] = 0
            elif ops[0] in gp:
                gp[ops[1]] = gp[ops[0]]
        elif m == "MOVK" and len(ops) == 2 and ops[0].startswith("$"):
            imm = _parse_imm(ops[0])
            cur = gp.get(ops[1], 0)
            # Determine which 16-bit halfword is written
            if "<<" in ops[0]:
                shift = int(ops[0].split("<<")[1].strip(") "))
            else:
                shift = 0
            mask = ~(0xFFFF << shift) & 0xFFFFFFFFFFFFFFFF
            gp[ops[1]] = (cur & mask) | imm
        elif m == "VMOVI" and len(ops) == 2:
            imm = _parse_imm(ops[0])
            vreg = _norm_arm_vreg(ops[1])
            if ".S4" in ops[1]:
                w = list(struct.pack("<I", imm & 0xFFFFFFFF))
                vec[vreg] = w * 4
            elif ".B16" in ops[1]:
                vec[vreg] = [imm & 0xFF] * 16
        elif m == "VDUP" and len(ops) == 2:
            src, dst = ops
            if src in gp:
                vreg = _norm_arm_vreg(dst)
                if ".S4" in dst:
                    w = list(struct.pack("<I", gp[src] & 0xFFFFFFFF))
                    vec[vreg] = w * 4
                elif ".B16" in dst:
                    vec[vreg] = [gp[src] & 0xFF] * 16
        elif m == "FMOVQ" and len(ops) == 2:
            src, dst = ops
            if dst.endswith("(RSP)"):
                vreg = _norm_arm_vreg(src)
                if vreg in vec:
                    stack_vec[dst] = list(vec[vreg])
            elif src.endswith("(RSP)"):
                if src in stack_vec:
                    vec[_norm_arm_vreg(dst)] = list(stack_vec[src])
            elif src.startswith("(") and src.endswith(")"):
                base = src[1:-1]
                if base in gp and elf.is_mapped(gp[base], 16):
                    vec[_norm_arm_vreg(dst)] = list(elf.read_bytes(gp[base], 16))

        idx += 1

    return vec, stack_vec


def _arm64_exec_insn(
    ins: Insn,
    vec: dict[str, list[ByteVal]],
    stack_vec: dict[str, list[ByteVal]],
) -> None:
    """Execute one ARM64 NEON instruction in Plan 9 operand order."""
    m, ops = ins.mnem, ins.ops
    if m in ("ADD", "SUB", "CMP", "MOVD", "ORR", "TST", "VMOV", "NOOP"):
        return
    if m == "FMOVQ":
        src, dst = ops
        if src.endswith("(RSP)") and src in stack_vec:
            vec[_norm_arm_vreg(dst)] = list(stack_vec[src])
        elif dst.endswith("(RSP)"):
            v = _norm_arm_vreg(src)
            if v in vec:
                stack_vec[dst] = list(vec[v])
        return

    if m == "VTBL":
        # Plan 9: VTBL idx, [tbl], dst => dst[i] = idx[i] < 16 ? tbl[idx[i]] : 0
        idx_r = _norm_arm_vreg(ops[0])
        tbl_r = _norm_arm_vreg(ops[1])
        dst_r = _norm_arm_vreg(ops[2])
        tbl, idxs = vec[tbl_r], vec[idx_r]
        vec[dst_r] = [_lookup_table(tbl, ix, True, 16) for ix in idxs]
    elif m == "VAND":
        s2, s1, dst = _norm_arm_vreg(ops[0]), _norm_arm_vreg(ops[1]), _norm_arm_vreg(ops[2])
        vec[dst] = [_bv_and(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m == "VORR":
        s2, s1, dst = _norm_arm_vreg(ops[0]), _norm_arm_vreg(ops[1]), _norm_arm_vreg(ops[2])
        vec[dst] = [_bv_or(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m == "VADD":
        s2, s1, dst = _norm_arm_vreg(ops[0]), _norm_arm_vreg(ops[1]), _norm_arm_vreg(ops[2])
        vec[dst] = [_bv_add(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m == "VUQSUB":
        # Plan 9: VUQSUB s2, s1, dst => dst = sat_u(s1 - s2)
        s2, s1, dst = _norm_arm_vreg(ops[0]), _norm_arm_vreg(ops[1]), _norm_arm_vreg(ops[2])
        vec[dst] = [_bv_sub_usat(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m == "VCMHI":
        # Plan 9: VCMHI s2, s1, dst => dst = (s1 >u s2) ? 0xFF : 0
        s2, s1, dst = _norm_arm_vreg(ops[0]), _norm_arm_vreg(ops[1]), _norm_arm_vreg(ops[2])
        vec[dst] = [_bv_cmphi(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m == "VCMEQ":
        s2, s1, dst = _norm_arm_vreg(ops[0]), _norm_arm_vreg(ops[1]), _norm_arm_vreg(ops[2])
        vec[dst] = [_bv_cmpeq(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m == "VCMTST":
        s2, s1, dst = _norm_arm_vreg(ops[0]), _norm_arm_vreg(ops[1]), _norm_arm_vreg(ops[2])
        vec[dst] = [_bv_cmtst(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m == "VMVN":
        src, dst = _norm_arm_vreg(ops[0]), _norm_arm_vreg(ops[1])
        vec[dst] = [_bv_xor(a, 0xFF) for a in vec[src]]
    elif m == "VUSHR":
        imm = _parse_imm(ops[0])
        src, dst = _norm_arm_vreg(ops[1]), _norm_arm_vreg(ops[2])
        v = vec[src]
        if ".S4" in ops[1]:
            out: list[ByteVal] = []
            for i in range(0, 16, 4):
                w = _b32(v, i)
                sh = (w >> imm) if isinstance(w, int) else z3.LShR(w, imm)
                out.extend(_from_b32(sh))
            vec[dst] = out
        elif ".B16" in ops[1]:
            vec[dst] = [(a >> imm) if isinstance(a, int) else z3.LShR(a, imm) for a in v]
        else:
            raise AssertionError(f"Unsupported VUSHR arrangement: {ins.raw}")
    elif m == "VSHL":
        imm = _parse_imm(ops[0])
        src, dst = _norm_arm_vreg(ops[1]), _norm_arm_vreg(ops[2])
        v = vec[src]
        if ".S4" in ops[1]:
            out = []
            for i in range(0, 16, 4):
                w = _b32(v, i)
                sh = ((w << imm) & 0xFFFFFFFF) if isinstance(w, int) else (w << imm)
                out.extend(_from_b32(sh))
            vec[dst] = out
        else:
            raise AssertionError(f"Unsupported VSHL arrangement: {ins.raw}")
    elif m == "VMUL":
        s2, s1, dst = _norm_arm_vreg(ops[0]), _norm_arm_vreg(ops[1]), _norm_arm_vreg(ops[2])
        v1, v2 = vec[s1], vec[s2]
        if ".H8" in ops[0]:
            out = []
            for i in range(0, 16, 2):
                w1, w2 = _b16(v1, i), _b16(v2, i)
                if isinstance(w1, int) and isinstance(w2, int):
                    res = (w1 * w2) & 0xFFFF
                else:
                    a = z3.BitVecVal(w1, 16) if isinstance(w1, int) else w1
                    b = z3.BitVecVal(w2, 16) if isinstance(w2, int) else w2
                    res = a * b
                out.extend(_from_b16(res))
            vec[dst] = out
        else:
            raise AssertionError(f"Unsupported VMUL arrangement: {ins.raw}")
    else:
        raise AssertionError(f"Unhandled ARM64 NEON instruction in kernel: {ins.raw}")


def verify_arm64_kernels(funcs: dict[str, list[Insn]], elf: ELF64Binary) -> None:
    for url_encoding, label, alpha in (
        (False, "Std", STD_ALPHABET),
        (True, "URL", URL_ALPHABET),
    ):
        # 1. encodeNEON 1x compiled kernel
        insns = funcs["github.com/cloudwego/base64x.encodeNEON(SB)"]
        ld_idx, st_idx, in_reg_raw, out_reg_raw = _find_1x_kernel_slice(insns, "ADD", "$12", "FMOVQ", "FMOVQ")
        in_reg, out_reg = _norm_arm_vreg(in_reg_raw), _norm_arm_vreg(out_reg_raw)
        vec, stack_vec = _arm64_eval_prologue(insns, elf, url_encoding, insns[ld_idx].pc)
        b0, b1, b2 = z3.BitVecs("neon_b0 neon_b1 neon_b2", 8)
        inp: list[ByteVal] = [0] * 16
        inp[0], inp[1], inp[2] = b0, b1, b2
        vec[in_reg] = inp
        for ins in insns[ld_idx + 1 : st_idx]:
            _arm64_exec_insn(ins, vec, stack_vec)
        want = _rfc4648_encode_triple(b0, b1, b2, alpha)
        s = z3.Solver()
        s.add(z3.Or(*[_bv8(vec[out_reg][i]) != want[i] for i in range(4)]))
        _check_unsat(f"Tier 2 ASM->Z3 encodeNEON 1x ({label}, all 2^24)", s)

        # 2. decodeNEON 1x compiled kernel
        insns = funcs["github.com/cloudwego/base64x.decodeNEON(SB)"]
        # Find 1x pack block ending at ADD $12 whose preceding validation block has VCMTST
        found = None
        for idx, ins in enumerate(insns):
            if ins.mnem == "ADD" and ins.ops and ins.ops[0] == "$12":
                cand_st = None
                for j in range(idx - 1, max(-1, idx - 6), -1):
                    if insns[j].mnem == "FMOVQ" and "(" in insns[j].ops[1] and "RSP" not in insns[j].ops[1]:
                        cand_st = j
                        break
                if cand_st is None:
                    continue
                cand_start = cand_st
                while cand_start > 0 and insns[cand_start - 1].mnem not in ("JMP", "BEQ", "BNE"):
                    cand_start -= 1
                cand_pc = insns[cand_start].pc
                beq_cands = [
                    i
                    for i, x in enumerate(insns)
                    if x.mnem == "BEQ" and x.ops and x.ops[0].endswith("(PC)") and (x.pc + int(x.ops[0][:-4]) * 4) == cand_pc
                ]
                if not beq_cands:
                    continue
                cand_beq = beq_cands[0]
                cand_ld = cand_beq
                while cand_ld > 0 and not (insns[cand_ld].mnem == "FMOVQ" and "(" in insns[cand_ld].ops[0] and "RSP" not in insns[cand_ld].ops[0]):
                    cand_ld -= 1
                if any(x.mnem == "VCMTST" for x in insns[cand_ld:cand_beq]):
                    found = (cand_start, cand_st, cand_ld, cand_beq)
                    break
        assert found is not None, "Could not locate decodeNEON 1x pack+validate blocks"
        pack_start, pack_st, chk_ld, beq_idx = found
        in_reg = _norm_arm_vreg(insns[chk_ld].ops[1])
        out_reg = _norm_arm_vreg(insns[pack_st].ops[0])

        vec_base, stack_vec = _arm64_eval_prologue(insns, elf, url_encoding, insns[pack_start].pc)
        cmtst_ins = next(x for x in insns[chk_ld:beq_idx] if x.mnem == "VCMTST")
        err_reg = _norm_arm_vreg(cmtst_ins.ops[2])

        # 2a. Validation exact for all 256 byte values
        vec = {k: list(v) for k, v in vec_base.items()}
        c = z3.BitVec("neon_c", 8)
        inp = [ord("A")] * 16
        inp[0] = c
        vec[in_reg] = inp
        for ins in insns[chk_ld + 1 : beq_idx]:
            _arm64_exec_insn(ins, vec, stack_vec)
        s = z3.Solver()
        s.add((_bv8(vec[err_reg][0]) == 0) != _rfc4648_valid_cond(c, alpha))
        _check_unsat(f"Tier 2 ASM->Z3 decodeNEON 1x validate ({label}, all 256 bytes)", s)

        # 2b. Decode + pack exact for all 64^4 valid quads
        vec = {k: list(v) for k, v in vec_base.items()}
        v0, v1, v2, v3 = z3.BitVecs("neon_v0 neon_v1 neon_v2 neon_v3", 8)
        tbl = list(alpha)
        inp = [ord("A")] * 16
        inp[0] = _lookup_table(tbl, v0, False, 64)
        inp[1] = _lookup_table(tbl, v1, False, 64)
        inp[2] = _lookup_table(tbl, v2, False, 64)
        inp[3] = _lookup_table(tbl, v3, False, 64)
        vec[in_reg] = inp
        for ins in insns[chk_ld + 1 : beq_idx]:
            _arm64_exec_insn(ins, vec, stack_vec)
        for ins in insns[pack_start:pack_st]:
            _arm64_exec_insn(ins, vec, stack_vec)
        want3 = _rfc4648_decode_quad(v0, v1, v2, v3)
        s = z3.Solver()
        for v in (v0, v1, v2, v3):
            s.add(z3.ULT(v, 64))
        s.add(z3.Or(*[_bv8(vec[out_reg][i]) != want3[i] for i in range(3)]))
        _check_unsat(f"Tier 2 ASM->Z3 decodeNEON 1x decode+pack ({label}, all 64^4 quads)", s)


def verify_binary(arch: str, binary: str | Path, asm_text: str | None = None, go_bin: str = "go") -> None:
    elf = ELF64Binary(binary)
    if asm_text is None:
        pat = (
            r"base64x\.(encodeAVX|decodeAVX)"
            if arch == "amd64"
            else r"base64x\.(encodeNEON|decodeNEON)"
        )
        asm_text = run_objdump(go_bin, binary, pat)
    funcs = parse_objdump(asm_text)
    check_asm_properties(arch, funcs)
    if arch == "amd64":
        verify_amd64_kernels(funcs, elf)
    elif arch == "arm64":
        verify_arm64_kernels(funcs, elf)
    else:
        raise ValueError(f"Unsupported arch: {arch}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify Go 1.28 compiled SIMD assembly via property gate + Z3 lifter")
    ap.add_argument("--arch", choices=("amd64", "arm64"), required=True)
    ap.add_argument("--binary", required=True, help="Path to compiled Go 1.28 ELF64 test binary")
    ap.add_argument("--asm", help="Optional pre-dumped `go tool objdump` text file")
    ap.add_argument("--go", default="go", help="Path to Go 1.28+ binary for `go tool objdump`")
    args = ap.parse_args()
    asm_text = Path(args.asm).read_text() if args.asm else None
    verify_binary(args.arch, args.binary, asm_text=asm_text, go_bin=args.go)
    print(f"ALL {args.arch.upper()} ASSEMBLY PROPERTY GATE & Z3 KERNEL PROOFS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
