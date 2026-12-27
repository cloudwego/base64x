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

"""Mutation test suite for verification/prove_go127_simd.py.

Confirms that corrupting real tables, permutes, bitmasks, or safety guards in
base64x_simd_amd64.go causes prove_go127_simd.verify_source() to FAIL.
"""

import contextlib
import io
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import prove_go127_simd as proof  # noqa: E402


def run_mutations() -> None:
    src, sha, commit = proof.load_go_source()

    # Baseline must pass.
    with contextlib.redirect_stdout(io.StringIO()):
        proof.verify_source(src, sha=sha, commit=commit)
    print("[OK] Baseline proof passes.")

    mutations = [
        ("corrupt avx2DecPack both lanes", "2, 1, 0, 6, 5, 4,", "0, 1, 2, 6, 5, 4,", True),
        ("corrupt avx2DecPerm", "0, 1, 2, 4, 5, 6, 3, 7", "0, 1, 2, 3, 4, 5, 6, 7", False),
        ("corrupt encode mask0 (Z3 sat)", "0x0FC0FC00", "0x00000000", True),
        ("corrupt decode madd1 (Z3 sat)", "0x01400140", "0x01400141", True),
        ("corrupt AVX2 encode LUT (Z3 sat)", "71, 252, 252, 252,", "72, 252, 252, 252,", True),
        ("remove short-padding guard", "if pad+nb != 4 {", "if false {", False),
        ("reintroduce unsafe LoadUint8x64Part", "copy(tmp[:48], src[si:si+48])", "_, _ = archsimd.LoadUint8x64Part(src[si:])", False),
    ]

    for name, old, new, replace_all in mutations:
        if old not in src:
            raise RuntimeError(f"Mutation target not found for {name}: {old!r}")
        mutated = src.replace(old, new) if replace_all else src.replace(old, new, 1)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                proof.verify_source(mutated, sha="mutated", commit="mutated")
        except RuntimeError as exc:
            print(f"[OK] Mutation caught ({name}): {exc}")
        else:
            raise RuntimeError(f"MUTATION ESCAPED! Proof unexpectedly passed for: {name}")

    print(f"\nALL {len(mutations)} MUTATION TESTS CAUGHT.")


if __name__ == "__main__":
    run_mutations()
