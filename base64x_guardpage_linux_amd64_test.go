// Copyright 2026 CloudWeGo Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//go:build go1.27 && goexperiment.simd && linux && amd64 && !noasm && !appengine
// +build go1.27,goexperiment.simd,linux,amd64,!noasm,!appengine

package base64x

import (
	"bytes"
	"encoding/base64"
	"math/rand"
	"os"
	"syscall"
	"testing"
)

// TestSIMDGuardPageMemorySafety maps a readable/writable page immediately followed
// by a PROT_NONE guard page, places src and dst flush against the guard boundary,
// and exercises Encode and Decode across all critical vector/tail sizes so any
// 1-byte out-of-bounds read or write immediately faults with SIGSEGV.
func TestSIMDGuardPageMemorySafety(t *testing.T) {
	pageSize := os.Getpagesize()
	mem, err := syscall.Mmap(-1, 0, 2*pageSize, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		t.Fatalf("mmap failed: %v", err)
	}
	defer func() { _ = syscall.Munmap(mem) }()

	// Second page is PROT_NONE guard page: any read/write past mem[:pageSize] faults.
	if err := syscall.Mprotect(mem[pageSize:], syscall.PROT_NONE); err != nil {
		t.Fatalf("mprotect PROT_NONE failed: %v", err)
	}

	dstMem, err := syscall.Mmap(-1, 0, 2*pageSize, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		t.Fatalf("mmap dst failed: %v", err)
	}
	defer func() { _ = syscall.Munmap(dstMem) }()
	if err := syscall.Mprotect(dstMem[pageSize:], syscall.PROT_NONE); err != nil {
		t.Fatalf("mprotect dst PROT_NONE failed: %v", err)
	}

	origVBMI, origAVX2 := hasAVX512VBMI, hasAVX2
	defer func() {
		hasAVX512VBMI, hasAVX2 = origVBMI, origAVX2
	}()

	type tier struct {
		name   string
		vbmi   bool
		avx2   bool
		enable bool
	}
	tiers := []tier{
		{"AVX512VBMI", true, true, hasAVX512VBMI},
		{"AVX2", false, true, hasAVX2},
		{"Scalar", false, false, true},
	}

	// Specifically includes 12, 16, 36, 47, 48, 49, 63, 64, 96, 100, 128, 192, 208, 256, 300.
	sizes := make([]int, 0, 128)
	for sz := 1; sz <= 100; sz++ {
		sizes = append(sizes, sz)
	}
	sizes = append(sizes, 105, 106, 127, 128, 129, 191, 192, 193, 207, 208, 209, 255, 256, 257, 300)

	for _, tr := range tiers {
		if !tr.enable {
			continue
		}
		t.Run(tr.name, func(t *testing.T) {
			hasAVX512VBMI, hasAVX2 = tr.vbmi, tr.avx2
			rng := rand.New(rand.NewSource(7))

			for _, enc := range []struct {
				name string
				e    Encoding
				std  *base64.Encoding
			}{
				{"Std", StdEncoding, base64.StdEncoding},
				{"RawStd", RawStdEncoding, base64.RawStdEncoding},
				{"URL", URLEncoding, base64.URLEncoding},
				{"RawURL", RawURLEncoding, base64.RawURLEncoding},
			} {
				for _, sz := range sizes {
					raw := make([]byte, sz)
					_, _ = rng.Read(raw)

					// Place raw flush against end of readable page.
					src := mem[pageSize-sz : pageSize : pageSize]
					copy(src, raw)

					encLen := enc.e.EncodedLen(sz)
					encDst := dstMem[pageSize-encLen : pageSize : pageSize]
					enc.e.Encode(encDst, src)

					wantEnc := enc.std.EncodeToString(raw)
					if string(encDst) != wantEnc {
						t.Fatalf("%s/%s sz=%d guard-page encode mismatch", tr.name, enc.name, sz)
					}

					// Place encoded bytes flush against end of readable page, and decoded dst flush against writable page end.
					encSrc := mem[pageSize-encLen : pageSize : pageSize]
					copy(encSrc, encDst)
					decLen := enc.e.DecodedLen(encLen)
					decDst := dstMem[pageSize-decLen : pageSize : pageSize]
					n, err := enc.e.Decode(decDst, encSrc)
					if err != nil || n != sz || !bytes.Equal(decDst[:n], raw) {
						t.Fatalf("%s/%s sz=%d guard-page decode mismatch: n=%d err=%v", tr.name, enc.name, sz, n, err)
					}
				}
			}
		})
	}
}
