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
	"encoding/base64"
	"errors"
	"testing"
)

func TestSimdJSONModeSemanticsAndErrorOffsets(t *testing.T) {
	// Raw CRLF is accepted in JSONStdEncoding, matching native/native.h.
	got, err := JSONStdEncoding.DecodeString("Zm9v\r\nYmFy")
	if err != nil {
		t.Fatalf("JSONStdEncoding.DecodeString(CRLF) error = %v", err)
	}
	if string(got) != "foobar" {
		t.Fatalf("JSONStdEncoding.DecodeString(CRLF) = %q, want %q", got, "foobar")
	}

	// Invalid escapes and raw quotes always return base64.CorruptInputError
	// (never *json.SyntaxError) with offsets mapped back to src.
	errCases := []struct {
		in      string
		wantPos base64.CorruptInputError
	}{
		{`Zm9v\x`, 4},
		{`Zm9v\`, 4},
		{`Zm9v\\YmFy`, 4},
		{`FPuc\u00809l+`, 4},
		{`QUJ"D`, 3},
		{`\/\/\/!`, 6},
		{`\u0051!`, 6},
		{`1234\/`, 4},
	}
	for _, tc := range errCases {
		_, err := JSONStdEncoding.DecodeString(tc.in)
		var ce base64.CorruptInputError
		if !errors.As(err, &ce) {
			t.Fatalf("JSONStdEncoding.DecodeString(%q) error = %T (%v), want base64.CorruptInputError", tc.in, err, err)
		}
		if ce != tc.wantPos {
			t.Fatalf("JSONStdEncoding.DecodeString(%q) error pos = %d, want %d", tc.in, int64(ce), int64(tc.wantPos))
		}
	}

	// Verify decodeStdlib error remapping on the non-AVX2 helper path as well.
	input, posMap, err := unescapeJSONBase64([]byte(`\u0051!`), nil, nil)
	if err != nil {
		t.Fatalf("unescapeJSONBase64() unexpected error = %v", err)
	}
	out := make([]byte, 0, 8)
	_, err = decodeStdlib(&out, input, _MODE_JSON)
	remapped := remapDecodeError(err, posMap, len(`\u0051!`))
	if remapped != base64.CorruptInputError(6) {
		t.Fatalf("remapDecodeError() = %T (%v), want CorruptInputError(6)", remapped, remapped)
	}
}

func TestSimdZeroAllocDecodeAndJSON(t *testing.T) {
	raw := bytes.Repeat([]byte("abc"), 1365) // 4095 bytes (> 224 bytes threshold)
	encoded := []byte(StdEncoding.EncodeToString(raw))
	dst := make([]byte, StdEncoding.DecodedLen(len(encoded)))

	allocs := testing.AllocsPerRun(100, func() {
		n, err := StdEncoding.Decode(dst, encoded)
		if err != nil || n != len(raw) {
			t.Fatalf("Decode() = (%d, %v)", n, err)
		}
	})
	if allocs != 0 {
		t.Fatalf("StdEncoding.Decode(4kB) allocs = %v, want 0", allocs)
	}

	jsonEsc := []byte(`FPu\rcA9l+\n`)
	jsonDst := make([]byte, JSONStdEncoding.DecodedLen(len(jsonEsc)))
	jsonAllocs := testing.AllocsPerRun(100, func() {
		n, err := JSONStdEncoding.Decode(jsonDst, jsonEsc)
		if err != nil || n != 6 {
			t.Fatalf("JSONStdEncoding.Decode() = (%d, %v)", n, err)
		}
	})
	if jsonAllocs != 0 {
		t.Fatalf("JSONStdEncoding.Decode(escaped <=256B) allocs = %v, want 0", jsonAllocs)
	}
}

func BenchmarkSimdEncode_4kB(b *testing.B) {
	src := bytes.Repeat([]byte("abc"), 1365) // 4095 bytes
	dst := make([]byte, StdEncoding.EncodedLen(len(src)))
	b.SetBytes(int64(len(src)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		StdEncoding.Encode(dst, src)
	}
}

func BenchmarkSimdDecode_4kB(b *testing.B) {
	raw := bytes.Repeat([]byte("abc"), 1365) // 4095 bytes
	src := []byte(StdEncoding.EncodeToString(raw))
	dst := make([]byte, StdEncoding.DecodedLen(len(src)))
	b.SetBytes(int64(len(src)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = StdEncoding.Decode(dst, src)
	}
}
