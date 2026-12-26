/*
 * Copyright 2026 CloudWeGo Authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package base64x

import (
	"bytes"
	"encoding/base64"
	"errors"
	"math"
	"strings"
	"testing"
)

var shortTailCases = []string{
	"QUJD/w=",
	"AB=",
	"QUJD/w=\n",
	"QQ=\n",
	strings.Repeat("QUJD", 16) + "/w=",
	strings.Repeat("QUJD", 8192) + "/w=",
}

func TestDecodeStringRejectsShortPaddedTails(t *testing.T) {
	for _, enc := range []Encoding{StdEncoding, URLEncoding, JSONStdEncoding} {
		for _, s := range shortTailCases {
			ret, err := enc.DecodeString(s)
			if err == nil {
				t.Fatalf("enc=%d input=%q: expected error, got %q (len=%d cap=%d)", enc, s, ret, len(ret), cap(ret))
			}
			// On fallback builds, JSONStdEncoding unquotes via encoding/json,
			// which rejects unescaped newlines with *json.SyntaxError.
			if enc != JSONStdEncoding || !strings.ContainsAny(s, "\r\n") {
				var ci base64.CorruptInputError
				if !errors.As(err, &ci) {
					t.Fatalf("enc=%d input=%q: expected CorruptInputError, got %T (%v)", enc, s, err, err)
				}
			}
			if ret != nil {
				t.Fatalf("enc=%d input=%q: error return must carry nil slice", enc, s)
			}
		}
	}

	// JSON-escaped short padded tail: "QUJD/w=" with '=' escaped as \u003d.
	if ret, err := JSONStdEncoding.DecodeString(`QUJD/w\u003d`); err == nil || ret != nil {
		t.Fatalf("JSONStdEncoding short escaped tail: expected error and nil slice, got ret=%q err=%v", ret, err)
	}

	// URL-safe alphabet short padded tails (no '/' that would fail before the tail).
	urlShortTails := []string{
		"QUJD_w=",
		"QUJD_w=\n",
		strings.Repeat("QUJD", 16) + "_w=",
		strings.Repeat("QUJD", 8192) + "_w=",
	}
	for _, s := range urlShortTails {
		ret, err := URLEncoding.DecodeString(s)
		if err == nil || ret != nil {
			t.Fatalf("URLEncoding.DecodeString(%q): expected error and nil slice, got ret=%q err=%v", s, ret, err)
		}
		var ci base64.CorruptInputError
		if !errors.As(err, &ci) {
			t.Fatalf("URLEncoding.DecodeString(%q): expected CorruptInputError, got %T (%v)", s, err, err)
		}
	}
	if ret, err := URLEncoding.DecodeString("QUJD_w=="); err != nil || !bytes.Equal(ret, []byte{'A', 'B', 'C', 0xff}) {
		t.Fatalf("URLEncoding valid control failed: ret=%x err=%v", ret, err)
	}
}

func TestDecodedLenMatchesStdlib(t *testing.T) {
	for n := 0; n < 128; n++ {
		if got, want := StdEncoding.DecodedLen(n), base64.StdEncoding.DecodedLen(n); got != want {
			t.Fatalf("StdEncoding.DecodedLen(%d) = %d, want %d", n, got, want)
		}
		if got, want := RawStdEncoding.DecodedLen(n), base64.RawStdEncoding.DecodedLen(n); got != want {
			t.Fatalf("RawStdEncoding.DecodedLen(%d) = %d, want %d", n, got, want)
		}
		if got, want := RawURLEncoding.DecodedLen(n), base64.RawURLEncoding.DecodedLen(n); got != want {
			t.Fatalf("RawURLEncoding.DecodedLen(%d) = %d, want %d", n, got, want)
		}
	}
	// Large inputs must not overflow intermediate multiplication in Raw DecodedLen.
	// Compute the exact mathematical floor(3*n/4) directly rather than comparing
	// against encoding/base64, because Go <= 1.21 stdlib had the n*6/8 overflow.
	for _, n := range []int{math.MaxInt/6 + 1, math.MaxInt - 3, math.MaxInt} {
		want := n - int((uint64(n)+3)/4)
		if got := RawStdEncoding.DecodedLen(n); got != want {
			t.Fatalf("RawStdEncoding.DecodedLen(%d) = %d, want %d", n, got, want)
		}
		if got := RawURLEncoding.DecodedLen(n); got != want {
			t.Fatalf("RawURLEncoding.DecodedLen(%d) = %d, want %d", n, got, want)
		}
	}
}

func TestDecodeWithStdlibDecodedLenCRLF(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"QUJD\n", "ABC"},
		{"FPuc\r\nA9l+", "\x14\xfb\x9c\x03\xd9\x7e"},
		{"\r\nFPucAw=\r=\n", "\x14\xfb\x9c\x03"},
	}
	for _, tc := range cases {
		dst := make([]byte, base64.StdEncoding.DecodedLen(len(tc.in)))
		n, err := StdEncoding.Decode(dst, []byte(tc.in))
		if err != nil {
			t.Fatalf("Decode(%q) unexpected error: %v", tc.in, err)
		}
		if string(dst[:n]) != tc.want {
			t.Fatalf("Decode(%q) = %q, want %q", tc.in, dst[:n], tc.want)
		}
	}
}

func TestDecodeUnsafeBoundedByCallerBuffer(t *testing.T) {
	src := strings.Repeat("QUJD", 5) + "QQ=="
	dst := make([]byte, 0, 8)
	buf := append(dst[:0:8], "PRE"...)
	n, err := StdEncoding.DecodeUnsafe(&buf, []byte(src))
	if err == nil {
		t.Fatalf("oversized DecodeUnsafe must fail, got n=%d", n)
	}
	if n != 0 {
		t.Fatalf("oversized DecodeUnsafe must return n=0, got %d", n)
	}
	if string(buf) != "PRE" {
		t.Fatalf("oversized DecodeUnsafe modified caller buffer prefix: got %q, want %q", buf, "PRE")
	}

	// Also test need <= cap(buf) but need > cap(buf)-len(buf) (need=6, cap=8, remain=5)
	// to verify the check uses remaining capacity rather than total capacity.
	n, err = StdEncoding.DecodeUnsafe(&buf, []byte("QUJDQUJD"))
	if err == nil || n != 0 || string(buf) != "PRE" {
		t.Fatalf("DecodeUnsafe exceeding remaining cap must fail without mutation: n=%d err=%v buf=%q", n, err, buf)
	}

	var nilBuf []byte
	if n, err := StdEncoding.DecodeUnsafe(&nilBuf, []byte(strings.Repeat("QUJD", 16))); err == nil || n != 0 || nilBuf != nil {
		t.Fatalf("DecodeUnsafe into nil buffer must fail without mutation, got n=%d err=%v len=%d", n, err, len(nilBuf))
	}
}

func TestRawShortInputsStillDecode(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"QQ", "A"},
		{"QUI", "AB"},
		{"QUJD", "ABC"},
		{"QUJDQQ", "ABCA"},
		{"QUJDQUI", "ABCAB"},
	}
	for _, tc := range cases {
		ret, err := RawStdEncoding.DecodeString(tc.in)
		if err != nil {
			t.Fatalf("RawStdEncoding.DecodeString(%q) failed: %v", tc.in, err)
		}
		if string(ret) != tc.want {
			t.Fatalf("RawStdEncoding.DecodeString(%q) = %q, want %q", tc.in, ret, tc.want)
		}
	}
}
