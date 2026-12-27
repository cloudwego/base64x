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

//go:build go1.27 && goexperiment.simd && amd64 && !noasm && !appengine
// +build go1.27,goexperiment.simd,amd64,!noasm,!appengine

package base64x

import (
	"bytes"
	"crypto/rand"
	"encoding/base64"
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"
)

func TestSIMDAllTiersAndEncodings(t *testing.T) {
	t.Logf("CPU dispatch: AVX512VBMI=%v AVX2=%v", hasAVX512VBMI, hasAVX2)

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

	origVBMI, origAVX2 := hasAVX512VBMI, hasAVX2
	defer func() {
		hasAVX512VBMI, hasAVX2 = origVBMI, origAVX2
	}()

	sizes := []int{0, 1, 2, 3, 5, 16, 31, 32, 35, 36, 47, 48, 49, 63, 64, 65, 96, 112, 128, 256, 1024, 4096}
	encs := []struct {
		name string
		enc  Encoding
		std  *base64.Encoding
	}{
		{"Std", StdEncoding, base64.StdEncoding},
		{"URL", URLEncoding, base64.URLEncoding},
		{"RawStd", RawStdEncoding, base64.RawStdEncoding},
		{"RawURL", RawURLEncoding, base64.RawURLEncoding},
	}

	for _, tr := range tiers {
		if !tr.enable {
			continue
		}
		t.Run(tr.name, func(t *testing.T) {
			hasAVX512VBMI, hasAVX2 = tr.vbmi, tr.avx2
			for _, e := range encs {
				for _, sz := range sizes {
					raw := make([]byte, sz)
					_, _ = rand.Read(raw)
					wantEnc := e.std.EncodeToString(raw)

					gotEnc := e.enc.EncodeToString(raw)
					if gotEnc != wantEnc {
						t.Fatalf("%s/%s sz=%d encode mismatch", tr.name, e.name, sz)
					}

					gotDec, err := e.enc.DecodeString(wantEnc)
					if err != nil || !bytes.Equal(gotDec, raw) {
						t.Fatalf("%s/%s sz=%d decode mismatch: err=%v len=%d", tr.name, e.name, sz, err, len(gotDec))
					}
				}
			}

			// Short padded tails must be rejected across Std, URL, JSON.
			for _, bad := range []string{
				"AB=", "QUJD/w=", "QUJD/w=\n", "QQ=\n",
				strings.Repeat("QUJD", 16) + "/w=",
				strings.Repeat("QUJD", 64) + "/w=",
			} {
				if ret, err := StdEncoding.DecodeString(bad); err == nil || ret != nil {
					t.Fatalf("%s StdEncoding accepted %q", tr.name, bad)
				}
				if ret, err := JSONStdEncoding.DecodeString(bad); err == nil || ret != nil {
					t.Fatalf("%s JSONStdEncoding accepted %q", tr.name, bad)
				}
			}
			for _, bad := range []string{"QUJD_w=", strings.Repeat("QUJD", 64) + "_w="} {
				var ci base64.CorruptInputError
				if ret, err := URLEncoding.DecodeString(bad); err == nil || ret != nil || !errors.As(err, &ci) {
					t.Fatalf("%s URLEncoding(%q): ret=%q err=%v", tr.name, bad, ret, err)
				}
			}
			if ret, err := JSONStdEncoding.DecodeString(`QUJD/w\u003d`); err == nil || ret != nil {
				t.Fatalf("%s JSON escaped short tail accepted", tr.name)
			}

			// DecodeUnsafe remaining capacity & prefix preservation.
			dst := make([]byte, 0, 8)
			buf := append(dst[:0:8], "PRE"...)
			if n, err := StdEncoding.DecodeUnsafe(&buf, []byte("QUJDQUJD")); err == nil || n != 0 || string(buf) != "PRE" {
				t.Fatalf("%s DecodeUnsafe remain check failed: n=%d err=%v buf=%q", tr.name, n, err, buf)
			}
		})
	}

	// Verify Raw DecodedLen overflow freedom.
	for _, n := range []int{math.MaxInt/6 + 1, math.MaxInt - 3, math.MaxInt} {
		want := n - int((uint64(n)+3)/4)
		if got := RawStdEncoding.DecodedLen(n); got != want {
			t.Fatalf("RawStdEncoding.DecodedLen(%d) = %d, want %d", n, got, want)
		}
	}
}

func BenchmarkSIMDBackend(b *testing.B) {
	for _, sz := range []int{64, 256, 1024, 4096, 65536, 1048576} {
		raw := make([]byte, sz)
		_, _ = rand.Read(raw)
		encLen := StdEncoding.EncodedLen(sz)
		encoded := make([]byte, encLen)
		base64.StdEncoding.Encode(encoded, raw)
		encOut := make([]byte, encLen)
		decOut := make([]byte, StdEncoding.DecodedLen(encLen))

		b.Run(fmt.Sprintf("Encode/stdlib/sz=%d", sz), func(b *testing.B) {
			b.SetBytes(int64(sz))
			for i := 0; i < b.N; i++ {
				base64.StdEncoding.Encode(encOut, raw)
			}
		})
		b.Run(fmt.Sprintf("Encode/base64x_simd/sz=%d", sz), func(b *testing.B) {
			b.SetBytes(int64(sz))
			for i := 0; i < b.N; i++ {
				StdEncoding.Encode(encOut, raw)
			}
		})
		b.Run(fmt.Sprintf("Decode/stdlib/sz=%d", sz), func(b *testing.B) {
			b.SetBytes(int64(encLen))
			for i := 0; i < b.N; i++ {
				if _, err := base64.StdEncoding.Decode(decOut, encoded); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(fmt.Sprintf("Decode/base64x_simd/sz=%d", sz), func(b *testing.B) {
			b.SetBytes(int64(encLen))
			for i := 0; i < b.N; i++ {
				if _, err := StdEncoding.Decode(decOut, encoded); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
