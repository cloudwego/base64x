#!/usr/bin/env python3
"""
Assembly-level property gate + CFG-aware straight-line SIMD kernel Z3 equivalence
verifier for Go 1.28+ compiled `simd/archsimd` ELF64 binaries
(AMD64 AVX-512VBMI/AVX2 & ARM64 NEON).

Tier 1 (Assembly Property Gate):
  - ISA purity: encodeAVX2 / decodeAVX2 must contain ZERO EVEX-encoded (0x62
    prefix) instructions, ZERO ZMM/K/X16-31/Y16-31 registers, and ZERO AVX-512
    mnemonics (prevents SIGILL on AVX2-only CPUs).
  - Zero heap allocations: all 6 SIMD functions must have ZERO calls to
    runtime.{newobject,makeslice,growslice,mallocgc,gcWriteBarrier,convT*},
    checked both in objdump and by scanning raw ELF bytes for `VZEROUPPER` +
    `CALL rel32` (`c5 f8 77 e8`) that Go 1.28rc1's objdump can desync on.
  - Mandatory hardware vectorization & exact compiled loop strides.

Tier 2 (Compiled Assembly -> Z3 BitVec Symbolic Lifter):
  - Reads ALL constant tables directly from file-backed ELF64 `.rodata`/
    `.noptrdata` segments (zero Python-reconstructed BSS tables).
  - Builds each function's real basic-block CFG, verifies `urlEncoding`
    dispatch bit selection (`BTL $0x0` / `TBZ $0`), finds a directed path
    from entry to each 1x kernel entry (hard-failing if unreachable), and
    propagates constants with clobber invalidation.
  - Symbolically executes the actual compiled 1x SIMD instructions for all 6
    kernels (Std + URL) in Z3 BitVecs, proving full-vector RFC 4648
    equivalence across all output groups (plus distinct-per-group witnesses
    to catch cross-lane aliasing like `avx2DecPerm[1]=0`) and verifying the
    complete scalar error-reduction sequence (`KMOVQ`+`TESTQ`,
    `VPMOVMSKB`+`TESTL`, NEON `VMOV D[0]/D[1]`+`ORR`+`TST`).
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import re
import struct
import subprocess
import sys
from pathlib import Path

import z3

STD_ALPHABET = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
URL_ALPHABET = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------------------
# ELF64 reader (file-backed .rodata/.noptrdata + .symtab, zero BSS fakes)
# ---------------------------------------------------------------------------

class ELF64Binary:
    def __init__(self, path: str | Path, expected_arch: str | None = None) -> None:
        self.path = Path(path)
        self.data = self.path.read_bytes()
        require(
            len(self.data) >= 64 and self.data[:4] == b"\x7fELF" and self.data[4] == 2 and self.data[5] == 1,
            f"{path} is not a 64-bit little-endian ELF binary",
        )
        (e_machine,) = struct.unpack_from("<H", self.data, 18)
        if expected_arch == "amd64":
            require(e_machine == 62, f"Expected EM_X86_64 (62), got e_machine={e_machine}")
        elif expected_arch == "arm64":
            require(e_machine == 183, f"Expected EM_AARCH64 (183), got e_machine={e_machine}")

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
                    # Prefer sized data/func symbols over zero-size aliases
                    prev = self.syms_by_addr.get(st_value)
                    if prev is None or (prev[1] == 0 and st_size > 0):
                        self.syms_by_addr[st_value] = (name, st_size)
                    self.syms_by_name[name] = (st_value, st_size)

    def is_file_backed(self, vaddr: int, size: int) -> bool:
        for va, fsz, _msz, _foff in self.segs:
            if va <= vaddr and vaddr + size <= va + fsz:
                return True
        return False

    def read_bytes(self, vaddr: int, size: int) -> bytes:
        for va, fsz, _msz, foff in self.segs:
            if va <= vaddr and vaddr + size <= va + fsz:
                return self.data[foff + (vaddr - va) : foff + (vaddr - va) + size]
        raise KeyError(f"vaddr 0x{vaddr:x} (size {size}) is not in file-backed ELF segments of {self.path}")

    def read_symbol(self, name: str, size: int) -> bytes:
        require(name in self.syms_by_name, f"Symbol {name} missing from ELF symtab")
        va, sym_sz = self.syms_by_name[name]
        if sym_sz != 0:
            require(sym_sz >= size, f"ELF symbol {name} has size {sym_sz} < requested {size}")
        return self.read_bytes(va, size)


# ---------------------------------------------------------------------------
# Disassembly parser
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Insn:
    file_line: str
    pc: int
    code_hex: str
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
                    code_hex=code_hex.lower(),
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
    "runtime.mallocgc",
    "runtime.gcWriteBarrier",
    "runtime.convT",
)

AVX512_ONLY_MNEMS = {
    "VPERMB",
    "VPERMI2B",
    "VPSRLVW",
    "VMOVDQU64",
    "VMOVDQU32",
    "VPCMPB",
    "KMOVQ",
    "VPANDD",
    "VPANDQ",
    "VPORD",
    "VPORQ",
    "VPXORD",
    "VPTERNLOGD",
}

_AVX512_REG_RE = re.compile(r"\b(?:Z\d+|K[0-7]|[XY](?:1[6-9]|2\d|3[01]))\b")


def check_asm_properties(arch: str, funcs: dict[str, list[Insn]], elf: ELF64Binary) -> None:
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
        require(fn in funcs and len(funcs[fn]) > 0, f"Missing compiled function in objdump: {fn}")

    # 1. Zero heap allocation calls (objdump + raw ELF VZEROUPPER+CALL scan on AMD64)
    for fn in required_funcs:
        for insn in funcs[fn]:
            if insn.mnem == "CALL" and insn.ops:
                target = insn.ops[0]
                for bad in FORBIDDEN_ALLOC_CALLS:
                    require(
                        bad not in target,
                        f"Forbidden allocation/runtime call {target} in {fn} at 0x{insn.pc:x}",
                    )
        if arch == "amd64":
            sym_name = fn[:-4] if fn.endswith("(SB)") else fn
            if sym_name in elf.syms_by_name:
                fva, fsz = elf.syms_by_name[sym_name]
                if fsz > 8 and elf.is_file_backed(fva, fsz):
                    code = elf.read_bytes(fva, fsz)
                    # Scan for `c5 f8 77 e8 <rel32>` (VZEROUPPER followed by CALL rel32)
                    pos = 0
                    while True:
                        hit = code.find(b"\xc5\xf8\x77\xe8", pos)
                        if hit < 0 or hit + 8 > len(code):
                            break
                        (rel32,) = struct.unpack_from("<i", code, hit + 4)
                        call_target_va = fva + hit + 8 + rel32
                        sym = elf.syms_by_addr.get(call_target_va)
                        if sym is not None:
                            for bad in FORBIDDEN_ALLOC_CALLS:
                                require(
                                    bad not in sym[0],
                                    f"Forbidden allocation call {sym[0]} (after VZEROUPPER) in {fn} at 0x{fva + hit + 3:x}",
                                )
                        pos = hit + 4
    print(f"[PASS] Tier 1 ({arch}): zero heap allocation calls in all {len(required_funcs)} SIMD functions (objdump + raw ELF VZEROUPPER+CALL scan)")

    if arch == "amd64":
        # 2. ISA purity: AVX2 functions must never emit EVEX (0x62 prefix), ZMM/K/X16-31/Y16-31, or AVX-512 mnemonics
        for fn in (
            "github.com/cloudwego/base64x.encodeAVX2(SB)",
            "github.com/cloudwego/base64x.decodeAVX2(SB)",
        ):
            for insn in funcs[fn]:
                require(
                    not insn.code_hex.startswith("62"),
                    f"ISA purity violation: EVEX 0x62 machine code ({insn.code_hex}) leaked into {fn} at 0x{insn.pc:x}",
                )
                require(
                    insn.mnem not in AVX512_ONLY_MNEMS,
                    f"ISA purity violation: AVX-512 mnemonic {insn.mnem} leaked into {fn} at 0x{insn.pc:x}",
                )
                for op in insn.ops:
                    require(
                        _AVX512_REG_RE.search(op) is None,
                        f"ISA purity violation: AVX-512 register {op} leaked into {fn} at 0x{insn.pc:x}",
                    )
        print("[PASS] Tier 1 (amd64): AVX2 ISA purity (0 EVEX 0x62 bytes, 0 ZMM/K/X16-31/Y16-31 regs, 0 AVX-512 mnemonics)")

        # 3. Mandatory hardware vectorization & exact compiled loop strides
        def must_have(fn: str, checks: list[tuple[str, str | None]]) -> None:
            insns = funcs[fn]
            for mnem, op_exact in checks:
                found = any(
                    i.mnem == mnem and (op_exact is None or any(o == op_exact for o in i.ops))
                    for i in insns
                )
                require(
                    found,
                    f"Vectorization/stride check failed in {fn}: missing {mnem} {op_exact or ''}".strip(),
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
                ("ADDQ", "$0xc0"),
                ("ADDQ", "$0x100"),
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
                ("ADDQ", "$0x60"),
                ("SUBQ", "$-0x80"),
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
                ("ADDQ", "$0xc0"),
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
                ("ADDQ", "$0x60"),
            ],
        )
        print("[PASS] Tier 1 (amd64): mandatory SIMD lowering & exact 1x/4x compiled loop strides verified")

    else:  # arm64
        def must_have_arm(fn: str, checks: list[tuple[str, str | None]]) -> None:
            insns = funcs[fn]
            for mnem, op_exact in checks:
                found = any(
                    i.mnem == mnem and (op_exact is None or any(o == op_exact for o in i.ops))
                    for i in insns
                )
                require(
                    found,
                    f"Vectorization/stride check failed in {fn}: missing {mnem} {op_exact or ''}".strip(),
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
                ("ADD", "$16"),
                ("ADD", "$48"),
                ("ADD", "$64"),
            ],
        )
        print("[PASS] Tier 1 (arm64): mandatory NEON lowering & exact 1x/4x compiled loop strides verified")


# ---------------------------------------------------------------------------
# Z3 BitVec vector helpers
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
    return _bv8(a) < _bv8(b)


def _sat_i16(val: z3.BitVecRef) -> z3.BitVecRef:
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
    m = re.search(r"\b[VF](\d+)\b", op)
    require(m is not None, f"Not an ARM64 vector reg: {op}")
    return f"V{m.group(1)}"


def _check_unsat(name: str, solver: z3.Solver) -> None:
    solver.set("timeout", 30000)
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


def _rfc4648_encode_concrete(b0: int, b1: int, b2: int, alpha: bytes) -> list[int]:
    return [
        alpha[(b0 >> 2) & 0x3F],
        alpha[((b0 & 0x03) << 4) | ((b1 >> 4) & 0x0F)],
        alpha[((b1 & 0x0F) << 2) | ((b2 >> 6) & 0x03)],
        alpha[b2 & 0x3F],
    ]


def _rfc4648_valid_cond(c: z3.BitVecRef, alpha: bytes) -> z3.BoolRef:
    return z3.Or(*[c == z3.BitVecVal(ch, 8) for ch in alpha])


def _rfc4648_decode_quad(v0: z3.BitVecRef, v1: z3.BitVecRef, v2: z3.BitVecRef, v3: z3.BitVecRef) -> list[z3.BitVecRef]:
    o0 = z3.Concat(z3.Extract(5, 0, v0), z3.Extract(5, 4, v1))
    o1 = z3.Concat(z3.Extract(3, 0, v1), z3.Extract(5, 2, v2))
    o2 = z3.Concat(z3.Extract(1, 0, v2), z3.Extract(5, 0, v3))
    return [o0, o1, o2]


def _rfc4648_decode_concrete(v0: int, v1: int, v2: int, v3: int) -> list[int]:
    return [
        ((v0 & 0x3F) << 2) | ((v1 >> 4) & 0x03),
        ((v1 & 0x0F) << 4) | ((v2 >> 2) & 0x0F),
        ((v2 & 0x03) << 6) | (v3 & 0x3F),
    ]


# ---------------------------------------------------------------------------
# CFG path finder (guarantees real reachability from entry to stop_pc)
# ---------------------------------------------------------------------------

def _find_cfg_path_amd64(insns: list[Insn], url_encoding: bool, stop_pc: int, is_decode: bool) -> list[int]:
    pc_to_idx = {ins.pc: i for i, ins in enumerate(insns)}
    require(stop_pc in pc_to_idx, f"AMD64 stop_pc 0x{stop_pc:x} not found in function")
    stop_idx = pc_to_idx[stop_pc]

    # Locate the unique urlEncoding dispatch branch in the prologue
    url_branch_idx: int | None = None
    for i in range(1, min(len(insns), 40)):
        prev, cur = insns[i - 1], insns[i]
        if is_decode:
            if prev.mnem == "BTL" and cur.mnem in ("JAE", "JB"):
                require(
                    prev.ops and prev.ops[0] == "$0x0",
                    f"AMD64 urlEncoding dispatch must test bit $0x0, got {prev.raw}",
                )
                url_branch_idx = i
                break
        else:
            if prev.mnem == "TESTB" and cur.mnem in ("JE", "JNE"):
                url_branch_idx = i
                break
    require(url_branch_idx is not None, f"Could not find urlEncoding dispatch branch in AMD64 prologue (is_decode={is_decode})")

    # BFS over real CFG edges (excluding early-exit scalar calls & RET)
    parent: dict[int, int | None] = {0: None}
    q: collections.deque[int] = collections.deque([0])
    while q:
        u = q.popleft()
        if u == stop_idx:
            path: list[int] = []
            cur_i: int | None = u
            while cur_i is not None:
                path.append(cur_i)
                cur_i = parent[cur_i]
            path.reverse()
            return path
        ins = insns[u]
        m, ops = ins.mnem, ins.ops
        if m == "RET":
            continue
        if m == "CALL" and ops and any(k in ops[0] for k in ("encodeScalar", "decodeScalar", "decodeBlockScalar", "panicBounds", "morestack")):
            continue

        succs: list[int] = []
        if u == url_branch_idx:
            take = (not url_encoding) if m in ("JE", "JAE") else url_encoding
            if take and ops and ops[0].startswith("0x") and int(ops[0], 16) in pc_to_idx:
                succs.append(pc_to_idx[int(ops[0], 16)])
            elif not take and u + 1 < len(insns):
                succs.append(u + 1)
        elif m == "JMP":
            if ops and ops[0].startswith("0x") and int(ops[0], 16) in pc_to_idx:
                succs.append(pc_to_idx[int(ops[0], 16)])
        elif m in ("JE", "JNE", "JL", "JGE", "JLE", "JB", "JAE", "JA", "JG"):
            if u + 1 < len(insns):
                succs.append(u + 1)
            if ops and ops[0].startswith("0x") and int(ops[0], 16) in pc_to_idx:
                succs.append(pc_to_idx[int(ops[0], 16)])
        else:
            if u + 1 < len(insns):
                succs.append(u + 1)

        for v in succs:
            if v not in parent:
                parent[v] = u
                q.append(v)

    raise AssertionError(f"AMD64 CFG path from entry to stop_pc 0x{stop_pc:x} (url={url_encoding}) is UNREACHABLE")


def _find_cfg_path_arm64(insns: list[Insn], url_encoding: bool, stop_pc: int) -> list[int]:
    pc_to_idx = {ins.pc: i for i, ins in enumerate(insns)}
    require(stop_pc in pc_to_idx, f"ARM64 stop_pc 0x{stop_pc:x} not found in function")
    stop_idx = pc_to_idx[stop_pc]

    url_branch_idx: int | None = None
    for i in range(min(len(insns), 40)):
        if insns[i].mnem == "TBZ":
            require(
                insns[i].ops and insns[i].ops[0] == "$0",
                f"ARM64 urlEncoding dispatch TBZ must test bit $0, got {insns[i].raw}",
            )
            url_branch_idx = i
            break
    require(url_branch_idx is not None, "Could not find TBZ $0 urlEncoding dispatch branch in ARM64 prologue")

    def rel_target(ins: Insn, tok: str) -> int | None:
        if tok.endswith("(PC)"):
            t = ins.pc + int(tok[:-4]) * 4
            return pc_to_idx.get(t)
        return None

    parent: dict[int, int | None] = {0: None}
    q: collections.deque[int] = collections.deque([0])
    while q:
        u = q.popleft()
        if u == stop_idx:
            path: list[int] = []
            cur_i: int | None = u
            while cur_i is not None:
                path.append(cur_i)
                cur_i = parent[cur_i]
            path.reverse()
            return path
        ins = insns[u]
        m, ops = ins.mnem, ins.ops
        if m == "RET":
            continue
        if m == "CALL" and ops and any(k in ops[0] for k in ("encodeScalar", "decodeScalar", "decodeBlockScalar", "panicBounds", "morestack")):
            continue

        succs: list[int] = []
        if u == url_branch_idx:
            # TBZ $0, reg, target -> branch taken when bit 0 == 0 (Std)
            if not url_encoding:
                t = rel_target(ins, ops[2])
                if t is not None:
                    succs.append(t)
            elif u + 1 < len(insns):
                succs.append(u + 1)
        elif m == "JMP":
            t = rel_target(ins, ops[0]) if ops else None
            if t is not None:
                succs.append(t)
        elif m in ("BLT", "BGE", "BLS", "BCC", "BEQ", "BNE", "CBZ", "CBNZ", "TBZ", "TBNZ"):
            if u + 1 < len(insns):
                succs.append(u + 1)
            t = rel_target(ins, ops[-1]) if ops else None
            if t is not None:
                succs.append(t)
        else:
            if u + 1 < len(insns):
                succs.append(u + 1)

        for v in succs:
            if v not in parent:
                parent[v] = u
                q.append(v)

    raise AssertionError(f"ARM64 CFG path from entry to stop_pc 0x{stop_pc:x} (url={url_encoding}) is UNREACHABLE")


# ---------------------------------------------------------------------------
# Tier 2A: AMD64 CFG-Aware Prologue Evaluator + Instruction Lifter
# ---------------------------------------------------------------------------

def _amd64_eval_prologue(
    insns: list[Insn],
    elf: ELF64Binary,
    url_encoding: bool,
    stop_pc: int,
    is_decode: bool,
) -> tuple[dict[str, list[ByteVal]], dict[str, list[ByteVal]]]:
    path = _find_cfg_path_amd64(insns, url_encoding, stop_pc, is_decode)
    require(insns[path[-1]].pc == stop_pc, f"CFG path did not terminate at stop_pc 0x{stop_pc:x}")

    gp: dict[str, int | str] = {}
    vec: dict[str, list[ByteVal]] = {}
    stack_vec: dict[str, list[ByteVal]] = {}
    recent_vzeroupper = 0

    for pos, idx in enumerate(path[:-1]):
        ins = insns[idx]
        m, ops = ins.mnem, ins.ops
        if m == "VZEROUPPER":
            recent_vzeroupper = 16
            continue
        if recent_vzeroupper > 0:
            recent_vzeroupper -= 1

        if m == "CALL":
            # Caller-saved registers are clobbered by CALL; spilled stack slots survive
            gp.clear()
            vec.clear()
            continue

        if m == "MOVL" and len(ops) == 2:
            src, dst = ops
            if src.startswith("$"):
                gp[dst] = _parse_imm(src) & 0xFFFFFFFF
            elif src in gp and isinstance(gp[src], int):
                gp[dst] = gp[src] & 0xFFFFFFFF
            else:
                gp.pop(dst, None)
        elif m == "MOVQ" and len(ops) == 2:
            src, dst = ops
            if src.startswith("$"):
                gp[dst] = _parse_imm(src) & 0xFFFFFFFFFFFFFFFF
            elif src in gp:
                gp[dst] = gp[src]
            else:
                gp.pop(dst, None)
        elif m == "XORL" and len(ops) == 2 and ops[0] == ops[1]:
            gp[ops[1]] = 0
        elif m == "LEAQ" and len(ops) == 2:
            src, dst = ops
            if src.endswith("(SB)"):
                gp[dst] = src[:-4]
            else:
                gp.pop(dst, None)
        elif m in ("VMOVD", "VMOVQ") and len(ops) == 2:
            src, dst = ops
            val = gp.get(src) if isinstance(gp.get(src), int) else None
            # Only recover a swallowed `MOVL $imm32, reg` from ELF bytes when
            # VZEROUPPER desync actually occurred right before this instruction.
            if val is None and recent_vzeroupper > 0:
                reg32 = {"AX": 0, "CX": 1, "DX": 2, "BX": 3, "SP": 4, "BP": 5, "SI": 6, "DI": 7}
                reg64 = {"R8": 0, "R9": 1, "R10": 2, "R11": 3, "R12": 4, "R13": 5, "R14": 6, "R15": 7}
                if src in reg32 and elf.is_file_backed(ins.pc - 5, 5):
                    raw5 = elf.read_bytes(ins.pc - 5, 5)
                    if raw5[0] == 0xB8 + reg32[src]:
                        (val,) = struct.unpack_from("<I", raw5, 1)
                elif src in reg64 and elf.is_file_backed(ins.pc - 6, 6):
                    raw6 = elf.read_bytes(ins.pc - 6, 6)
                    if raw6[0] == 0x41 and raw6[1] == 0xB8 + reg64[src]:
                        (val,) = struct.unpack_from("<I", raw6, 2)
            if val is not None:
                if m == "VMOVD":
                    vec[dst] = list(struct.pack("<I", val & 0xFFFFFFFF)) + [0] * 12
                else:
                    vec[dst] = list(struct.pack("<Q", val & 0xFFFFFFFFFFFFFFFF)) + [0] * 8
            else:
                vec.pop(dst, None)
        elif m == "VPBROADCASTD" and len(ops) == 2:
            src, dst = ops
            if src in vec:
                w = vec[src][:4]
                width = 64 if dst.startswith("Z") else 32 if dst.startswith("Y") else 16
                vec[dst] = w * (width // 4)
            else:
                vec.pop(dst, None)
        elif m == "VPBROADCASTB" and len(ops) == 2:
            src, dst = ops
            if src in vec:
                b = vec[src][0]
                width = 64 if dst.startswith("Z") else 32 if dst.startswith("Y") else 16
                vec[dst] = [b] * width
            else:
                vec.pop(dst, None)
        elif m in ("VMOVDQU", "VMOVDQU64") and len(ops) == 2:
            src, dst = ops
            width = 64 if m == "VMOVDQU64" else 32
            if dst.endswith("(SP)"):
                if src in vec:
                    stack_vec[dst] = list(vec[src])
                else:
                    stack_vec.pop(dst, None)
            elif src.endswith("(SP)"):
                if src in stack_vec:
                    vec[dst] = list(stack_vec[src])
                else:
                    vec.pop(dst, None)
            elif src.startswith("0x") and "(" not in src:
                va = ins.next_pc + int(src, 16)
                vec[dst] = list(elf.read_bytes(va, width))
            elif src.startswith("0(") and src.endswith(")"):
                base = src[2:-1]
                if base in gp and isinstance(gp[base], str):
                    vec[dst] = list(elf.read_symbol(gp[base], width))
                else:
                    vec.pop(dst, None)
            elif src in vec:
                vec[dst] = list(vec[src])
            else:
                vec.pop(dst, None)
        else:
            # Invalidate destination GP/vector reg on any other instruction
            if ops:
                dst = ops[-1]
                if dst in gp:
                    gp.pop(dst, None)
                if dst in vec:
                    vec.pop(dst, None)

    return vec, stack_vec


def _amd64_exec_insn(
    ins: Insn,
    vec: dict[str, list[ByteVal]],
    stack_vec: dict[str, list[ByteVal]],
    kregs: dict[str, list[z3.BoolRef]],
) -> None:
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
        tbl_r, idx_r, dst = ops
        tbl, idxs = vec[tbl_r], vec[idx_r]
        vec[dst] = [_lookup_table(tbl, idx, False, 64) for idx in idxs]
    elif m == "VPERMI2B":
        tbl1_r, tbl0_r, dst = ops
        combined = vec[tbl0_r] + vec[tbl1_r]
        idxs = vec[dst]
        vec[dst] = [_lookup_table(combined, idx, False, 128) for idx in idxs]
    elif m == "VPSHUFB":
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
        s_b, u_a, dst = ops
        va, vb = vec[u_a], vec[s_b]
        out = []
        for i in range(0, len(va), 2):
            if isinstance(va[i], int) and isinstance(vb[i], int) and isinstance(va[i + 1], int) and isinstance(vb[i + 1], int):
                a0 = va[i] & 0xFF
                b0 = vb[i] - 256 if (vb[i] & 0x80) else (vb[i] & 0xFF)
                a1 = va[i + 1] & 0xFF
                b1 = vb[i + 1] - 256 if (vb[i + 1] & 0x80) else (vb[i + 1] & 0xFF)
                sval = max(-32768, min(32767, a0 * b0 + a1 * b1))
                out.extend(_from_b16(sval & 0xFFFF))
            else:
                a0 = z3.ZeroExt(24, _bv8(va[i]))
                b0 = z3.SignExt(24, _bv8(vb[i]))
                a1 = z3.ZeroExt(24, _bv8(va[i + 1]))
                b1 = z3.SignExt(24, _bv8(vb[i + 1]))
                out.extend(_from_b16(_sat_i16(a0 * b0 + a1 * b1)))
        vec[dst] = out
    elif m == "VPMADDWD":
        s2, s1, dst = ops
        v1, v2 = vec[s1], vec[s2]
        out = []
        for i in range(0, len(v1), 4):
            w10, w20 = _b16(v1, i), _b16(v2, i)
            w11, w21 = _b16(v1, i + 2), _b16(v2, i + 2)
            if all(isinstance(x, int) for x in (w10, w20, w11, w21)):
                s10 = w10 - 65536 if (w10 & 0x8000) else w10
                s20 = w20 - 65536 if (w20 & 0x8000) else w20
                s11 = w11 - 65536 if (w11 & 0x8000) else w11
                s21 = w21 - 65536 if (w21 & 0x8000) else w21
                out.extend(_from_b32((s10 * s20 + s11 * s21) & 0xFFFFFFFF))
            else:
                a0 = z3.SignExt(16, z3.BitVecVal(w10, 16) if isinstance(w10, int) else w10)
                b0 = z3.SignExt(16, z3.BitVecVal(w20, 16) if isinstance(w20, int) else w20)
                a1 = z3.SignExt(16, z3.BitVecVal(w11, 16) if isinstance(w11, int) else w11)
                b1 = z3.SignExt(16, z3.BitVecVal(w21, 16) if isinstance(w21, int) else w21)
                out.extend(_from_b32(a0 * b0 + a1 * b1))
        vec[dst] = out
    elif m == "VPERMD":
        src_r, idx_r, dst = ops
        src, idxs = vec[src_r], vec[idx_r]
        out = []
        for lane in range(8):
            ix = _b32(idxs, lane * 4)
            require(isinstance(ix, int), "Expected concrete index vector for VPERMD")
            sel = ix & 7
            out.extend(src[sel * 4 : sel * 4 + 4])
        vec[dst] = out
    elif m == "VPCMPB":
        imm, s2, s1, kdst = _parse_imm(ops[0]), ops[1], ops[2], ops[3]
        require(imm == 1, f"Unsupported VPCMPB imm {imm}")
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
    for idx, ins in enumerate(insns):
        if ins.mnem == stride_mnem and ins.ops and ins.ops[0] == stride_imm:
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


def _verify_amd64_error_reduction(chk_insns: list[Insn], kind: str) -> str:
    """Verify full-width scalar error reduction right before JE."""
    if kind == "vbmi":
        kmov = [x for x in chk_insns if x.mnem == "KMOVQ"]
        require(len(kmov) == 1, f"decodeAVX512VBMI 1x must reduce 64-bit opmask via KMOVQ, got {len(kmov)}")
        k_reg, gp_reg = kmov[0].ops[0], kmov[0].ops[1]
        testq = [x for x in chk_insns if x.mnem == "TESTQ" and x.ops == (gp_reg, gp_reg)]
        require(len(testq) == 1, f"decodeAVX512VBMI 1x must test all 64 error bits via TESTQ {gp_reg}, {gp_reg}")
        return k_reg
    elif kind == "avx2":
        movmsk = [x for x in chk_insns if x.mnem == "VPMOVMSKB"]
        require(len(movmsk) == 1, f"decodeAVX2 1x must reduce 32-byte error mask via VPMOVMSKB, got {len(movmsk)}")
        err_reg, gp_reg = movmsk[0].ops[0], movmsk[0].ops[1]
        testl = [x for x in chk_insns if x.mnem in ("TESTL", "TESTQ") and x.ops == (gp_reg, gp_reg)]
        require(len(testl) == 1, f"decodeAVX2 1x must test all 32 error bits via TESTL/TESTQ {gp_reg}, {gp_reg}")
        return err_reg
    raise ValueError(kind)


def verify_amd64_kernels(funcs: dict[str, list[Insn]], elf: ELF64Binary) -> None:
    for url_encoding, label, alpha in (
        (False, "Std", STD_ALPHABET),
        (True, "URL", URL_ALPHABET),
    ):
        # 1. encodeAVX512VBMI 1x (full 64B = all 16 groups + distinct witness)
        insns = funcs["github.com/cloudwego/base64x.encodeAVX512VBMI(SB)"]
        ld_idx, st_idx, in_reg, out_reg = _find_1x_kernel_slice(insns, "ADDQ", "$0x30", "VMOVDQU64", "VMOVDQU64")
        vec_base, stack_vec = _amd64_eval_prologue(insns, elf, url_encoding, insns[ld_idx].pc, is_decode=False)

        # 1a. Symbolic triple replicated across all 16 groups -> prove all 64 output bytes
        vec = {k: list(v) for k, v in vec_base.items()}
        b0, b1, b2 = z3.BitVecs("vbmi_b0 vbmi_b1 vbmi_b2", 8)
        inp: list[ByteVal] = [0] * 64
        for g in range(16):
            inp[3 * g + 0], inp[3 * g + 1], inp[3 * g + 2] = b0, b1, b2
        vec[in_reg] = inp
        kregs: dict[str, list[z3.BoolRef]] = {}
        for ins in insns[ld_idx + 1 : st_idx]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        want = _rfc4648_encode_triple(b0, b1, b2, alpha)
        s = z3.Solver()
        s.add(z3.Or(*[_bv8(vec[out_reg][4 * g + i]) != want[i] for g in range(16) for i in range(4)]))
        _check_unsat(f"Tier 2 ASM->Z3 encodeAVX512VBMI 1x ({label}, all 16 groups/64B, all 2^24)", s)

        # 1b. Distinct-per-group concrete witness (catches cross-group aliasing)
        vec = {k: list(v) for k, v in vec_base.items()}
        cinp: list[ByteVal] = [(i * 37 + 11) & 0xFF for i in range(64)]
        vec[in_reg] = cinp
        for ins in insns[ld_idx + 1 : st_idx]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        for g in range(16):
            exp = _rfc4648_encode_concrete(cinp[3 * g], cinp[3 * g + 1], cinp[3 * g + 2], alpha)
            require(vec[out_reg][4 * g : 4 * g + 4] == exp, f"encodeAVX512VBMI 1x distinct witness mismatch at group {g}")

        # 2. encodeAVX2 1x (full 32B = all 8 groups + distinct witness)
        insns = funcs["github.com/cloudwego/base64x.encodeAVX2(SB)"]
        ld_idx, st_idx, in_reg, out_reg = _find_1x_kernel_slice(insns, "ADDQ", "$0x18", "VMOVDQU", "VMOVDQU")
        vec_base, stack_vec = _amd64_eval_prologue(insns, elf, url_encoding, insns[ld_idx].pc, is_decode=False)

        vec = {k: list(v) for k, v in vec_base.items()}
        b0, b1, b2 = z3.BitVecs("avx2_b0 avx2_b1 avx2_b2", 8)
        inp = [0] * 32
        # AVX2 loads at si-4: src[0..23] sits at bytes 4..27
        for g in range(8):
            inp[4 + 3 * g + 0], inp[4 + 3 * g + 1], inp[4 + 3 * g + 2] = b0, b1, b2
        vec[in_reg] = inp
        for ins in insns[ld_idx + 1 : st_idx]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        want = _rfc4648_encode_triple(b0, b1, b2, alpha)
        s = z3.Solver()
        s.add(z3.Or(*[_bv8(vec[out_reg][4 * g + i]) != want[i] for g in range(8) for i in range(4)]))
        _check_unsat(f"Tier 2 ASM->Z3 encodeAVX2 1x ({label}, all 8 groups/32B, all 2^24)", s)

        vec = {k: list(v) for k, v in vec_base.items()}
        cinp = [(i * 41 + 7) & 0xFF for i in range(32)]
        vec[in_reg] = cinp
        for ins in insns[ld_idx + 1 : st_idx]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        for g in range(8):
            exp = _rfc4648_encode_concrete(cinp[4 + 3 * g], cinp[4 + 3 * g + 1], cinp[4 + 3 * g + 2], alpha)
            require(vec[out_reg][4 * g : 4 * g + 4] == exp, f"encodeAVX2 1x distinct witness mismatch at group {g}")

        # 3. decodeAVX512VBMI 1x (full 64B validate + KMOVQ/TESTQ + full 48B decode+pack + distinct witness)
        insns = funcs["github.com/cloudwego/base64x.decodeAVX512VBMI(SB)"]
        pack_st = None
        for idx, ins in enumerate(insns):
            if ins.mnem == "ADDQ" and ins.ops and ins.ops[0] == "$0x30":
                for j in range(idx - 1, max(-1, idx - 6), -1):
                    if insns[j].mnem == "VMOVDQU64" and "(" in insns[j].ops[1] and "SP" not in insns[j].ops[1]:
                        pack_st = j
                        break
                if pack_st is not None:
                    break
        require(pack_st is not None, "Could not locate decodeAVX512VBMI 1x pack block")
        pack_start = pack_st
        while pack_start > 0 and insns[pack_start - 1].mnem in ("VPMADDUBSW", "VPMADDWD", "VPERMB", "LEAQ"):
            pack_start -= 1
        pack_pc = insns[pack_start].pc
        je_idx = next(i for i, x in enumerate(insns) if x.mnem == "JE" and x.ops and int(x.ops[0], 16) == pack_pc)
        chk_ld = je_idx
        while chk_ld > 0 and not (insns[chk_ld].mnem == "VMOVDQU64" and "(" in insns[chk_ld].ops[0] and "SP" not in insns[chk_ld].ops[0]):
            chk_ld -= 1
        in_reg = insns[chk_ld].ops[1]
        out_reg = insns[pack_st].ops[0]

        k_reg = _verify_amd64_error_reduction(insns[chk_ld + 1 : je_idx], "vbmi")
        vec_base, stack_vec = _amd64_eval_prologue(insns, elf, url_encoding, insns[chk_ld].pc, is_decode=True)

        # 3a. Validation exact across ALL 64 byte positions
        vec = {k: list(v) for k, v in vec_base.items()}
        kregs = {}
        c = z3.BitVec("vbmi_c", 8)
        vec[in_reg] = [c] * 64
        for ins in insns[chk_ld + 1 : je_idx]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        valid_c = _rfc4648_valid_cond(c, alpha)
        s = z3.Solver()
        s.add(z3.Or(*[(z3.Not(kregs[k_reg][i])) != valid_c for i in range(64)]))
        _check_unsat(f"Tier 2 ASM->Z3 decodeAVX512VBMI 1x validate ({label}, all 64 bytes + KMOVQ/TESTQ)", s)

        # 3b. Decode + pack exact across ALL 16 groups / 48 output bytes
        vec = {k: list(v) for k, v in vec_base.items()}
        kregs = {}
        v0, v1, v2, v3 = z3.BitVecs("vbmi_v0 vbmi_v1 vbmi_v2 vbmi_v3", 8)
        tbl = list(alpha)
        q4 = [_lookup_table(tbl, v, False, 64) for v in (v0, v1, v2, v3)]
        vec[in_reg] = q4 * 16
        for ins in insns[chk_ld + 1 : je_idx]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        for ins in insns[pack_start:pack_st]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        want3 = _rfc4648_decode_quad(v0, v1, v2, v3)
        s = z3.Solver()
        for v in (v0, v1, v2, v3):
            s.add(z3.ULT(v, 64))
        s.add(z3.Or(*[_bv8(vec[out_reg][3 * g + i]) != want3[i] for g in range(16) for i in range(3)]))
        _check_unsat(f"Tier 2 ASM->Z3 decodeAVX512VBMI 1x decode+pack ({label}, all 16 groups/48B, all 64^4 quads)", s)

        # 3c. Distinct-per-group concrete witness
        vec = {k: list(v) for k, v in vec_base.items()}
        kregs = {}
        cvals = [(i * 13 + 5) & 0x3F for i in range(64)]
        vec[in_reg] = [alpha[v] for v in cvals]
        for ins in insns[chk_ld + 1 : je_idx]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        for ins in insns[pack_start:pack_st]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        for g in range(16):
            exp3 = _rfc4648_decode_concrete(*cvals[4 * g : 4 * g + 4])
            require(vec[out_reg][3 * g : 3 * g + 3] == exp3, f"decodeAVX512VBMI 1x distinct witness mismatch at group {g}")

        # 4. decodeAVX2 1x (full 32B validate + VPMOVMSKB/TESTL + full 24B decode+pack + distinct witness)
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
        require(pack_st is not None, "Could not locate decodeAVX2 1x pack block")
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

        err_reg = _verify_amd64_error_reduction(insns[chk_ld + 1 : je_idx], "avx2")
        vec_base, stack_vec = _amd64_eval_prologue(insns, elf, url_encoding, insns[chk_ld].pc, is_decode=True)

        # 4a. Validation exact across ALL 32 byte positions
        vec = {k: list(v) for k, v in vec_base.items()}
        c = z3.BitVec("avx2_c", 8)
        vec[in_reg] = [c] * 32
        for ins in insns[chk_ld + 1 : je_idx]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        valid_c = _rfc4648_valid_cond(c, alpha)
        s = z3.Solver()
        s.add(z3.Or(*[(z3.Extract(7, 7, _bv8(vec[err_reg][i])) == 0) != valid_c for i in range(32)]))
        _check_unsat(f"Tier 2 ASM->Z3 decodeAVX2 1x validate ({label}, all 32 bytes + VPMOVMSKB/TESTL)", s)

        # 4b. Decode + pack exact across ALL 8 groups / 24 output bytes (verifies VPERMD cross-lane compaction!)
        vec = {k: list(v) for k, v in vec_base.items()}
        v0, v1, v2, v3 = z3.BitVecs("avx2_v0 avx2_v1 avx2_v2 avx2_v3", 8)
        tbl = list(alpha)
        q4 = [_lookup_table(tbl, v, False, 64) for v in (v0, v1, v2, v3)]
        vec[in_reg] = q4 * 8
        for ins in insns[chk_ld + 1 : je_idx]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        for ins in insns[pack_start:pack_st]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        want3 = _rfc4648_decode_quad(v0, v1, v2, v3)
        s = z3.Solver()
        for v in (v0, v1, v2, v3):
            s.add(z3.ULT(v, 64))
        s.add(z3.Or(*[_bv8(vec[out_reg][3 * g + i]) != want3[i] for g in range(8) for i in range(3)]))
        _check_unsat(f"Tier 2 ASM->Z3 decodeAVX2 1x decode+pack ({label}, all 8 groups/24B, all 64^4 quads)", s)

        # 4c. Distinct-per-group concrete witness (catches avx2DecPerm[1]=0 and upper-lane bugs!)
        vec = {k: list(v) for k, v in vec_base.items()}
        cvals = [(i * 17 + 3) & 0x3F for i in range(32)]
        vec[in_reg] = [alpha[v] for v in cvals]
        for ins in insns[chk_ld + 1 : je_idx]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        for ins in insns[pack_start:pack_st]:
            _amd64_exec_insn(ins, vec, stack_vec, kregs)
        for g in range(8):
            exp3 = _rfc4648_decode_concrete(*cvals[4 * g : 4 * g + 4])
            require(
                vec[out_reg][3 * g : 3 * g + 3] == exp3,
                f"decodeAVX2 1x distinct witness mismatch at group {g} (VPERMD/cross-lane check): got {vec[out_reg][3*g:3*g+3]}, want {exp3}",
            )


# ---------------------------------------------------------------------------
# Tier 2B: ARM64 NEON CFG-Aware Prologue Evaluator + Instruction Lifter
# ---------------------------------------------------------------------------

def _arm64_eval_prologue(
    insns: list[Insn],
    elf: ELF64Binary,
    url_encoding: bool,
    stop_pc: int,
) -> tuple[dict[str, list[ByteVal]], dict[str, list[ByteVal]]]:
    path = _find_cfg_path_arm64(insns, url_encoding, stop_pc)
    require(insns[path[-1]].pc == stop_pc, f"ARM64 CFG path did not terminate at stop_pc 0x{stop_pc:x}")

    gp: dict[str, int] = {}
    vec: dict[str, list[ByteVal]] = {}
    stack_vec: dict[str, list[ByteVal]] = {}

    for idx in path[:-1]:
        ins = insns[idx]
        m, ops = ins.mnem, ins.ops

        if m == "CALL":
            gp.clear()
            vec.clear()
            continue
        if m == "ADRP" and len(ops) == 2 and ops[0].endswith("(PC)"):
            off = int(ops[0][:-4])
            gp[ops[1]] = (ins.pc & ~0xFFF) + off
        elif m == "ADD" and len(ops) == 3 and ops[0].startswith("$"):
            imm = _parse_imm(ops[0])
            if ops[1] in gp:
                gp[ops[2]] = (gp[ops[1]] + imm) & 0xFFFFFFFFFFFFFFFF
            else:
                gp.pop(ops[2], None)
        elif m == "MOVD" and len(ops) == 2:
            if ops[0].startswith("$"):
                gp[ops[1]] = _parse_imm(ops[0]) & 0xFFFFFFFFFFFFFFFF
            elif ops[0] == "ZR":
                gp[ops[1]] = 0
            elif ops[0] in gp:
                gp[ops[1]] = gp[ops[0]]
            else:
                gp.pop(ops[1], None)
        elif m == "MOVK" and len(ops) == 2 and ops[0].startswith("$"):
            imm = _parse_imm(ops[0])
            cur = gp.get(ops[1], 0)
            shift = int(ops[0].split("<<")[1].strip(") ")) if "<<" in ops[0] else 0
            mask = ~(0xFFFF << shift) & 0xFFFFFFFFFFFFFFFF
            gp[ops[1]] = (cur & mask) | imm
        elif m == "VMOVI" and len(ops) == 2:
            imm = _parse_imm(ops[0])
            vreg = _norm_arm_vreg(ops[1])
            if ".S4" in ops[1]:
                vec[vreg] = list(struct.pack("<I", imm & 0xFFFFFFFF)) * 4
            elif ".B16" in ops[1]:
                vec[vreg] = [imm & 0xFF] * 16
            else:
                vec.pop(vreg, None)
        elif m == "VDUP" and len(ops) == 2:
            src, dst = ops
            vreg = _norm_arm_vreg(dst)
            if src in gp:
                if ".S4" in dst:
                    vec[vreg] = list(struct.pack("<I", gp[src] & 0xFFFFFFFF)) * 4
                elif ".B16" in dst:
                    vec[vreg] = [gp[src] & 0xFF] * 16
                else:
                    vec.pop(vreg, None)
            else:
                vec.pop(vreg, None)
        elif m == "FMOVQ" and len(ops) == 2:
            src, dst = ops
            if dst.endswith("(RSP)"):
                vreg = _norm_arm_vreg(src)
                if vreg in vec:
                    stack_vec[dst] = list(vec[vreg])
                else:
                    stack_vec.pop(dst, None)
            elif src.endswith("(RSP)"):
                vreg = _norm_arm_vreg(dst)
                if src in stack_vec:
                    vec[vreg] = list(stack_vec[src])
                else:
                    vec.pop(vreg, None)
            elif src.startswith("(") and src.endswith(")"):
                base = src[1:-1]
                vreg = _norm_arm_vreg(dst)
                if base in gp and elf.is_file_backed(gp[base], 16):
                    vec[vreg] = list(elf.read_bytes(gp[base], 16))
                else:
                    vec.pop(vreg, None)
        else:
            if ops:
                dst = ops[-1]
                if dst in gp:
                    gp.pop(dst, None)
                m_v = re.search(r"\b[VF](\d+)\b", dst)
                if m_v:
                    vec.pop(f"V{m_v.group(1)}", None)

    return vec, stack_vec


def _require_b16(ins: Insn, *ops: str) -> None:
    for op in ops:
        require(".B16" in op, f"ARM64 byte-vector instruction must use .B16 arrangement, got {ins.raw}")


def _arm64_exec_insn(
    ins: Insn,
    vec: dict[str, list[ByteVal]],
    stack_vec: dict[str, list[ByteVal]],
) -> None:
    m, ops = ins.mnem, ins.ops
    if m in ("ADD", "SUB", "CMP", "MOVD", "ORR", "TST", "NOOP"):
        return
    if m == "VMOV":
        # Scalar lane extract (e.g. VMOV V12.D[0], R10) -> verified by error-reduction checker
        if len(ops) == 2 and ("[" in ops[0] or ops[1].startswith("R")):
            return
        # 128-bit vector copy (e.g. VMOV Vsrc.B16, Vdst.B16)
        _require_b16(ins, ops[0], ops[1])
        vec[_norm_arm_vreg(ops[1])] = list(vec[_norm_arm_vreg(ops[0])])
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
        require("," not in ops[1], f"Multi-register VTBL table unsupported: {ins.raw}")
        _require_b16(ins, ops[0], ops[1], ops[2])
        idx_r = _norm_arm_vreg(ops[0])
        tbl_r = _norm_arm_vreg(ops[1])
        dst_r = _norm_arm_vreg(ops[2])
        tbl, idxs = vec[tbl_r], vec[idx_r]
        vec[dst_r] = [_lookup_table(tbl, ix, True, 16) for ix in idxs]
    elif m == "VAND":
        _require_b16(ins, ops[0], ops[1], ops[2])
        s2, s1, dst = _norm_arm_vreg(ops[0]), _norm_arm_vreg(ops[1]), _norm_arm_vreg(ops[2])
        vec[dst] = [_bv_and(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m == "VORR":
        _require_b16(ins, ops[0], ops[1], ops[2])
        s2, s1, dst = _norm_arm_vreg(ops[0]), _norm_arm_vreg(ops[1]), _norm_arm_vreg(ops[2])
        vec[dst] = [_bv_or(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m == "VADD":
        _require_b16(ins, ops[0], ops[1], ops[2])
        s2, s1, dst = _norm_arm_vreg(ops[0]), _norm_arm_vreg(ops[1]), _norm_arm_vreg(ops[2])
        vec[dst] = [_bv_add(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m == "VUQSUB":
        _require_b16(ins, ops[0], ops[1], ops[2])
        s2, s1, dst = _norm_arm_vreg(ops[0]), _norm_arm_vreg(ops[1]), _norm_arm_vreg(ops[2])
        vec[dst] = [_bv_sub_usat(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m == "VCMHI":
        _require_b16(ins, ops[0], ops[1], ops[2])
        s2, s1, dst = _norm_arm_vreg(ops[0]), _norm_arm_vreg(ops[1]), _norm_arm_vreg(ops[2])
        vec[dst] = [_bv_cmphi(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m == "VCMEQ":
        _require_b16(ins, ops[0], ops[1], ops[2])
        s2, s1, dst = _norm_arm_vreg(ops[0]), _norm_arm_vreg(ops[1]), _norm_arm_vreg(ops[2])
        vec[dst] = [_bv_cmpeq(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m == "VCMTST":
        _require_b16(ins, ops[0], ops[1], ops[2])
        s2, s1, dst = _norm_arm_vreg(ops[0]), _norm_arm_vreg(ops[1]), _norm_arm_vreg(ops[2])
        vec[dst] = [_bv_cmtst(a, b) for a, b in zip(vec[s1], vec[s2])]
    elif m == "VMVN":
        _require_b16(ins, ops[0], ops[1])
        src, dst = _norm_arm_vreg(ops[0]), _norm_arm_vreg(ops[1])
        vec[dst] = [_bv_xor(a, 0xFF) for a in vec[src]]
    elif m == "VUSHR":
        imm = _parse_imm(ops[0])
        src, dst = _norm_arm_vreg(ops[1]), _norm_arm_vreg(ops[2])
        v = vec[src]
        if ".S4" in ops[1] and ".S4" in ops[2]:
            out: list[ByteVal] = []
            for i in range(0, 16, 4):
                w = _b32(v, i)
                sh = (w >> imm) if isinstance(w, int) else z3.LShR(w, imm)
                out.extend(_from_b32(sh))
            vec[dst] = out
        elif ".B16" in ops[1] and ".B16" in ops[2]:
            vec[dst] = [(a >> imm) if isinstance(a, int) else z3.LShR(a, imm) for a in v]
        else:
            raise AssertionError(f"Unsupported VUSHR arrangement: {ins.raw}")
    elif m == "VSHL":
        imm = _parse_imm(ops[0])
        src, dst = _norm_arm_vreg(ops[1]), _norm_arm_vreg(ops[2])
        require(".S4" in ops[1] and ".S4" in ops[2], f"Unsupported VSHL arrangement: {ins.raw}")
        v = vec[src]
        out = []
        for i in range(0, 16, 4):
            w = _b32(v, i)
            sh = ((w << imm) & 0xFFFFFFFF) if isinstance(w, int) else (w << imm)
            out.extend(_from_b32(sh))
        vec[dst] = out
    elif m == "VMUL":
        require(".H8" in ops[0] and ".H8" in ops[1] and ".H8" in ops[2], f"Unsupported VMUL arrangement: {ins.raw}")
        s2, s1, dst = _norm_arm_vreg(ops[0]), _norm_arm_vreg(ops[1]), _norm_arm_vreg(ops[2])
        v1, v2 = vec[s1], vec[s2]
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
        raise AssertionError(f"Unhandled ARM64 NEON instruction in kernel: {ins.raw}")


def _verify_arm64_error_reduction(chk_insns: list[Insn], err_reg: str) -> None:
    """Verify full 128-bit NEON error reduction: VMOV err.D[0] + VMOV err.D[1] + ORR + TST."""
    d0 = [x for x in chk_insns if x.mnem == "VMOV" and len(x.ops) == 2 and x.ops[0] == f"{err_reg}.D[0]"]
    d1 = [x for x in chk_insns if x.mnem == "VMOV" and len(x.ops) == 2 and x.ops[0] == f"{err_reg}.D[1]"]
    require(len(d0) == 1 and len(d1) == 1, f"decodeNEON 1x must extract BOTH {err_reg}.D[0] and {err_reg}.D[1] for full 16B error check")
    r0, r1 = d0[0].ops[1], d1[0].ops[1]
    orr = [x for x in chk_insns if x.mnem == "ORR" and len(x.ops) == 3 and {x.ops[0], x.ops[1]} == {r0, r1}]
    require(len(orr) == 1, f"decodeNEON 1x must ORR {r0} and {r1} to combine both 64-bit halves")
    r_comb = orr[0].ops[2]
    # 0x0101010101010101 = 72340172838076673 tests bit 0 of every byte lane (VCMTST yields 0x00 or 0xFF)
    tst = [x for x in chk_insns if x.mnem == "TST" and len(x.ops) == 2 and x.ops[1] == r_comb and _parse_imm(x.ops[0]) == 0x0101010101010101]
    require(len(tst) == 1, f"decodeNEON 1x must TST $0x0101010101010101, {r_comb}")


def verify_arm64_kernels(funcs: dict[str, list[Insn]], elf: ELF64Binary) -> None:
    for url_encoding, label, alpha in (
        (False, "Std", STD_ALPHABET),
        (True, "URL", URL_ALPHABET),
    ):
        # 1. encodeNEON 1x (full 16B = all 4 groups + distinct witness)
        insns = funcs["github.com/cloudwego/base64x.encodeNEON(SB)"]
        ld_idx, st_idx, in_reg_raw, out_reg_raw = _find_1x_kernel_slice(insns, "ADD", "$12", "FMOVQ", "FMOVQ")
        in_reg, out_reg = _norm_arm_vreg(in_reg_raw), _norm_arm_vreg(out_reg_raw)
        vec_base, stack_vec = _arm64_eval_prologue(insns, elf, url_encoding, insns[ld_idx].pc)

        vec = {k: list(v) for k, v in vec_base.items()}
        b0, b1, b2 = z3.BitVecs("neon_b0 neon_b1 neon_b2", 8)
        inp: list[ByteVal] = [0] * 16
        for g in range(4):
            inp[3 * g + 0], inp[3 * g + 1], inp[3 * g + 2] = b0, b1, b2
        vec[in_reg] = inp
        for ins in insns[ld_idx + 1 : st_idx]:
            _arm64_exec_insn(ins, vec, stack_vec)
        want = _rfc4648_encode_triple(b0, b1, b2, alpha)
        s = z3.Solver()
        s.add(z3.Or(*[_bv8(vec[out_reg][4 * g + i]) != want[i] for g in range(4) for i in range(4)]))
        _check_unsat(f"Tier 2 ASM->Z3 encodeNEON 1x ({label}, all 4 groups/16B, all 2^24)", s)

        vec = {k: list(v) for k, v in vec_base.items()}
        cinp: list[ByteVal] = [(i * 29 + 13) & 0xFF for i in range(16)]
        vec[in_reg] = cinp
        for ins in insns[ld_idx + 1 : st_idx]:
            _arm64_exec_insn(ins, vec, stack_vec)
        for g in range(4):
            exp = _rfc4648_encode_concrete(cinp[3 * g], cinp[3 * g + 1], cinp[3 * g + 2], alpha)
            require(vec[out_reg][4 * g : 4 * g + 4] == exp, f"encodeNEON 1x distinct witness mismatch at group {g}")

        # 2. decodeNEON 1x (full 16B validate + D[0]/D[1]+ORR+TST + full 12B decode+pack + distinct witness)
        insns = funcs["github.com/cloudwego/base64x.decodeNEON(SB)"]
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
        require(found is not None, "Could not locate decodeNEON 1x pack+validate blocks")
        pack_start, pack_st, chk_ld, beq_idx = found
        in_reg = _norm_arm_vreg(insns[chk_ld].ops[1])
        out_reg = _norm_arm_vreg(insns[pack_st].ops[0])

        cmtst_ins = next(x for x in insns[chk_ld:beq_idx] if x.mnem == "VCMTST")
        err_reg = _norm_arm_vreg(cmtst_ins.ops[2])
        _verify_arm64_error_reduction(insns[chk_ld + 1 : beq_idx], err_reg)

        vec_base, stack_vec = _arm64_eval_prologue(insns, elf, url_encoding, insns[chk_ld].pc)

        # 2a. Validation exact across ALL 16 byte positions
        vec = {k: list(v) for k, v in vec_base.items()}
        c = z3.BitVec("neon_c", 8)
        vec[in_reg] = [c] * 16
        for ins in insns[chk_ld + 1 : beq_idx]:
            _arm64_exec_insn(ins, vec, stack_vec)
        valid_c = _rfc4648_valid_cond(c, alpha)
        s = z3.Solver()
        s.add(z3.Or(*[(_bv8(vec[err_reg][i]) == 0) != valid_c for i in range(16)]))
        _check_unsat(f"Tier 2 ASM->Z3 decodeNEON 1x validate ({label}, all 16 bytes + D[0]/D[1]+ORR+TST)", s)

        # 2b. Decode + pack exact across ALL 4 groups / 12 output bytes
        vec = {k: list(v) for k, v in vec_base.items()}
        v0, v1, v2, v3 = z3.BitVecs("neon_v0 neon_v1 neon_v2 neon_v3", 8)
        tbl = list(alpha)
        q4 = [_lookup_table(tbl, v, False, 64) for v in (v0, v1, v2, v3)]
        vec[in_reg] = q4 * 4
        for ins in insns[chk_ld + 1 : beq_idx]:
            _arm64_exec_insn(ins, vec, stack_vec)
        for ins in insns[pack_start:pack_st]:
            _arm64_exec_insn(ins, vec, stack_vec)
        want3 = _rfc4648_decode_quad(v0, v1, v2, v3)
        s = z3.Solver()
        for v in (v0, v1, v2, v3):
            s.add(z3.ULT(v, 64))
        s.add(z3.Or(*[_bv8(vec[out_reg][3 * g + i]) != want3[i] for g in range(4) for i in range(3)]))
        _check_unsat(f"Tier 2 ASM->Z3 decodeNEON 1x decode+pack ({label}, all 4 groups/12B, all 64^4 quads)", s)

        # 2c. Distinct-per-group concrete witness
        vec = {k: list(v) for k, v in vec_base.items()}
        cvals = [(i * 19 + 7) & 0x3F for i in range(16)]
        vec[in_reg] = [alpha[v] for v in cvals]
        for ins in insns[chk_ld + 1 : beq_idx]:
            _arm64_exec_insn(ins, vec, stack_vec)
        for ins in insns[pack_start:pack_st]:
            _arm64_exec_insn(ins, vec, stack_vec)
        for g in range(4):
            exp3 = _rfc4648_decode_concrete(*cvals[4 * g : 4 * g + 4])
            require(vec[out_reg][3 * g : 3 * g + 3] == exp3, f"decodeNEON 1x distinct witness mismatch at group {g}")


def verify_binary(arch: str, binary: str | Path, asm_text: str | None = None, go_bin: str = "go") -> None:
    elf = ELF64Binary(binary, expected_arch=arch)
    if asm_text is None:
        pat = (
            r"base64x\.(encodeAVX|decodeAVX)"
            if arch == "amd64"
            else r"base64x\.(encodeNEON|decodeNEON)"
        )
        asm_text = run_objdump(go_bin, binary, pat)
    funcs = parse_objdump(asm_text)
    check_asm_properties(arch, funcs, elf)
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
    ap.add_argument("--asm", help="Optional pre-dumped `go tool objdump` text file (for mutation testing)")
    ap.add_argument("--go", default="go", help="Path to Go 1.28+ binary for `go tool objdump`")
    args = ap.parse_args()
    asm_text = Path(args.asm).read_text() if args.asm else None
    verify_binary(args.arch, args.binary, asm_text=asm_text, go_bin=args.go)
    print(f"ALL {args.arch.upper()} ASSEMBLY PROPERTY GATE & Z3 KERNEL PROOFS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
