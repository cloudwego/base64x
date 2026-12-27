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

//go:build go1.28 && amd64 && !noasm && !appengine

package base64x

import (
	"bytes"
	"encoding/base64"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"os"
	"strings"
	"testing"
)

func requireSIMDTier(t *testing.T) {
	t.Helper()
	if req := os.Getenv("BASE64X_REQUIRE_SIMD_TIER"); req != "" {
		switch req {
		case "avx512vbmi":
			if !hasAVX512VBMI || !hasAVX2 {
				t.Fatalf("required SIMD tier %q not supported on this CPU (AVX512VBMI=%v AVX2=%v)", req, hasAVX512VBMI, hasAVX2)
			}
		case "avx2":
			if !hasAVX2 {
				t.Fatalf("required SIMD tier %q not supported on this CPU", req)
			}
		default:
			t.Fatalf("unknown BASE64X_REQUIRE_SIMD_TIER=%q", req)
		}
	}
}

func TestSIMDAllTiersAndEncodings(t *testing.T) {
	t.Logf("CPU dispatch: AVX512VBMI=%v AVX2=%v", hasAVX512VBMI, hasAVX2)
	requireSIMDTier(t)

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

	// Deterministic sizes covering all loop/tail thresholds (0..300 + 511..4096).
	sizes := make([]int, 0, 520)
	for sz := 0; sz <= 300; sz++ {
		sizes = append(sizes, sz)
	}
	sizes = append(sizes, 511, 512, 513, 1024, 4096)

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
			rng := rand.New(rand.NewSource(42))

			for _, e := range encs {
				for _, sz := range sizes {
					raw := make([]byte, sz)
					_, _ = rng.Read(raw)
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

			// Sentinel / canary test: Decode must NEVER write past DecodedLen(len(src)),
			// even when cap(dst) is larger than DecodedLen(len(src)).
			for _, inLen := range []int{4, 16, 32, 48, 64, 96, 128, 256, 300} {
				src := bytes.Repeat([]byte("A"), inLen)
				need := StdEncoding.DecodedLen(inLen)
				dst := bytes.Repeat([]byte{0xcc}, need+128)
				n, err := StdEncoding.Decode(dst, src)
				if err != nil || n != need {
					t.Fatalf("%s sentinel Decode(inLen=%d): n=%d want=%d err=%v", tr.name, inLen, n, need, err)
				}
				for i := need; i < len(dst); i++ {
					if dst[i] != 0xcc {
						t.Fatalf("%s sentinel overwritten at dst[%d]=0x%02x (inLen=%d need=%d)", tr.name, i, dst[i], inLen, need)
					}
				}
			}

			// In-place decode test (dst == src).
			for _, sz := range []int{0, 1, 2, 3, 12, 36, 48, 64, 128, 256, 300} {
				raw := make([]byte, sz)
				_, _ = rng.Read(raw)
				enc := StdEncoding.EncodeToString(raw)
				buf := []byte(enc)
				n, err := StdEncoding.Decode(buf, buf)
				if err != nil || !bytes.Equal(buf[:n], raw) {
					t.Fatalf("%s in-place Decode(sz=%d): n=%d err=%v", tr.name, sz, n, err)
				}
			}

			// Invalid byte at boundary/middle positions across vector + tail sizes.
			for _, inLen := range []int{4, 16, 32, 64, 80, 260} {
				base := bytes.Repeat([]byte("A"), inLen)
				for _, badByte := range []byte{'!', '@', 0x00, 0x7f, 0x80, 0xff} {
					for _, pos := range []int{0, 1, 15, inLen / 2, inLen - 1} {
						if pos >= inLen {
							continue
						}
						mut := append([]byte(nil), base...)
						mut[pos] = badByte
						var ci base64.CorruptInputError
						if _, err := StdEncoding.DecodeString(string(mut)); err == nil || !errors.As(err, &ci) {
							t.Fatalf("%s accepted bad byte 0x%02x at pos=%d/%d", tr.name, badByte, pos, inLen)
						}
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

			// JSON escapes: valid (\r, \n, \/, \uXXXX upper/lower) & invalid cases.
			validJSON := `QUJD\r\n\/w\u003d\u003D`
			gotJSON, err := JSONStdEncoding.DecodeString(validJSON)
			wantJSON, _ := base64.StdEncoding.DecodeString("QUJD/w==")
			if err != nil || !bytes.Equal(gotJSON, wantJSON) {
				t.Fatalf("%s valid JSON escape mismatch: got=%x want=%x err=%v", tr.name, gotJSON, wantJSON, err)
			}
			for _, badJSON := range []string{
				`QUJD/w\u003d`,  // short padded tail via \u003d
				`QUJD\`,         // trailing backslash
				`QUJD\u00`,      // truncated \u00
				`QUJD\u00GG`,    // invalid hex
				`QUJD\u0080AAA`, // non-ASCII \uXXXX
				`QUJD\x41AAA`,   // unsupported escape
				"QU\nJD",        // raw unescaped LF forbidden in RFC 8259 JSON string
				"QU\rJD",        // raw unescaped CR forbidden in RFC 8259 JSON string
				"QUJD/w==\n",    // raw unescaped LF after padding in JSON string
			} {
				if ret, err := JSONStdEncoding.DecodeString(badJSON); err == nil || ret != nil {
					t.Fatalf("%s JSONStdEncoding accepted invalid %q", tr.name, badJSON)
				}
			}

			// Multi-block (>=300B) CRLF & JSON-escape SIMD-resume tests (including in-place).
			chunk := strings.Repeat("QUJD", 25) // 100B base64 -> 75B raw
			multiCRLF := chunk + "\r\n" + chunk + "\n" + chunk + "/w=="
			wantMulti, _ := base64.StdEncoding.DecodeString(strings.ReplaceAll(strings.ReplaceAll(multiCRLF, "\r", ""), "\n", ""))
			gotMulti, err := StdEncoding.DecodeString(multiCRLF)
			if err != nil || !bytes.Equal(gotMulti, wantMulti) {
				t.Fatalf("%s multi-block CRLF decode mismatch: err=%v", tr.name, err)
			}
			inPlaceMulti := []byte(multiCRLF)
			nMulti, err := StdEncoding.Decode(inPlaceMulti, inPlaceMulti)
			if err != nil || !bytes.Equal(inPlaceMulti[:nMulti], wantMulti) {
				t.Fatalf("%s multi-block CRLF in-place decode mismatch: n=%d err=%v", tr.name, nMulti, err)
			}
			multiJSON := chunk + `\r\n` + chunk + `\/w\u003d\u003D`
			wantMultiJSON, _ := base64.StdEncoding.DecodeString(chunk + chunk + "/w==")
			gotMultiJSON, err := JSONStdEncoding.DecodeString(multiJSON)
			if err != nil || !bytes.Equal(gotMultiJSON, wantMultiJSON) {
				t.Fatalf("%s multi-block JSON escape decode mismatch: err=%v", tr.name, err)
			}

			// DecodeUnsafe remaining capacity & prefix preservation (exact small cap succeeds, too small fails).
			exact := make([]byte, 0, 1)
			if n, err := StdEncoding.DecodeUnsafe(&exact, []byte("TQ==")); err != nil || n != 1 || string(exact) != "M" {
				t.Fatalf("%s DecodeUnsafe exact cap failed: n=%d err=%v buf=%q", tr.name, n, err, exact)
			}
			dst := make([]byte, 0, 8)
			buf := append(dst[:0:8], "PRE"...)
			if n, err := StdEncoding.DecodeUnsafe(&buf, []byte("QUJDQUJD")); err == nil || n != 0 || string(buf) != "PRE" {
				t.Fatalf("%s DecodeUnsafe remain check failed: n=%d err=%v buf=%q", tr.name, n, err, buf)
			}
		})
	}

	// Verify Raw DecodedLen and Raw EncodedLen overflow freedom.
	for _, n := range []int{math.MaxInt/6 + 1, math.MaxInt - 3, math.MaxInt} {
		want := n - int((uint64(n)+3)/4)
		if got := RawStdEncoding.DecodedLen(n); got != want {
			t.Fatalf("RawStdEncoding.DecodedLen(%d) = %d, want %d", n, got, want)
		}
	}
	for _, n := range []int{0, 1, 2, 3, 1 << 60, (math.MaxInt / 4) * 3} {
		want := int((uint64(n)/3)*4 + ((uint64(n)%3)*8+5)/6)
		if got := RawStdEncoding.EncodedLen(n); got != want {
			t.Fatalf("RawStdEncoding.EncodedLen(%d) = %d, want %d", n, got, want)
		}
	}
}

func BenchmarkSIMDBackend(b *testing.B) {
	rng := rand.New(rand.NewSource(42))
	for _, sz := range []int{64, 256, 1024, 4096, 65536, 1048576} {
		raw := make([]byte, sz)
		_, _ = rng.Read(raw)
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
