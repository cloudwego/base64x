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

//go:build go1.28 && (amd64 || arm64) && !noasm && !appengine

package base64x

import "encoding/base64"

var (
	simdAlphabetStd = [64]uint8{
		'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P',
		'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'a', 'b', 'c', 'd', 'e', 'f',
		'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v',
		'w', 'x', 'y', 'z', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '+', '/',
	}
	simdAlphabetURL = [64]uint8{
		'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P',
		'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'a', 'b', 'c', 'd', 'e', 'f',
		'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v',
		'w', 'x', 'y', 'z', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '-', '_',
	}

	scalarDecTabStd = buildScalarDecTab(&simdAlphabetStd)
	scalarDecTabURL = buildScalarDecTab(&simdAlphabetURL)
)

func buildScalarDecTab(alpha *[64]uint8) [256]uint8 {
	var t [256]uint8
	for i := range t {
		t[i] = 0xff
	}
	for i, c := range alpha {
		t[c] = uint8(i)
	}
	return t
}

func encodeScalar(dst, src []byte, url, raw bool) {
	alpha := &simdAlphabetStd
	if url {
		alpha = &simdAlphabetURL
	}
	si, di := 0, 0
	n := len(src)
	for si+3 <= n {
		val := uint32(src[si])<<16 | uint32(src[si+1])<<8 | uint32(src[si+2])
		dst[di+0] = alpha[(val>>18)&0x3f]
		dst[di+1] = alpha[(val>>12)&0x3f]
		dst[di+2] = alpha[(val>>6)&0x3f]
		dst[di+3] = alpha[val&0x3f]
		si += 3
		di += 4
	}
	switch n - si {
	case 1:
		val := uint32(src[si]) << 16
		dst[di+0] = alpha[(val>>18)&0x3f]
		dst[di+1] = alpha[(val>>12)&0x3f]
		if !raw {
			dst[di+2] = '='
			dst[di+3] = '='
		}
	case 2:
		val := uint32(src[si])<<16 | uint32(src[si+1])<<8
		dst[di+0] = alpha[(val>>18)&0x3f]
		dst[di+1] = alpha[(val>>12)&0x3f]
		dst[di+2] = alpha[(val>>6)&0x3f]
		if !raw {
			dst[di+3] = '='
		}
	}
}

func decodeScalar(dst, src []byte, mode int) (int, error) {
	tab := &scalarDecTabStd
	if (mode & _MODE_URL) != 0 {
		tab = &scalarDecTabURL
	}
	return decodeScalarFrom(dst, src, 0, 0, tab, mode)
}

func decodeScalarFrom(dst, src []byte, si, di int, tab *[256]uint8, mode int) (int, error) {
	n := len(src)
	dn := len(dst)
	for si+4 <= n && di+3 <= dn {
		v0 := tab[src[si]]
		v1 := tab[src[si+1]]
		v2 := tab[src[si+2]]
		v3 := tab[src[si+3]]
		if (v0 | v1 | v2 | v3) == 0xff {
			var err error
			si, di, err = decodeBlockScalar(dst, src, si, di, tab, mode)
			if err != nil {
				return 0, err
			}
			continue
		}
		val := uint32(v0)<<18 | uint32(v1)<<12 | uint32(v2)<<6 | uint32(v3)
		dst[di+0] = byte(val >> 16)
		dst[di+1] = byte(val >> 8)
		dst[di+2] = byte(val)
		si += 4
		di += 3
	}
	for si < n {
		var err error
		si, di, err = decodeBlockScalar(dst, src, si, di, tab, mode)
		if err != nil {
			return 0, err
		}
	}
	return di, nil
}

func unescapeJSONChar(src []byte, pos int) (byte, int) {
	if pos >= len(src) {
		return 0xff, pos
	}
	switch src[pos] {
	case 'r':
		return '\r', pos + 1
	case 'n':
		return '\n', pos + 1
	case '/':
		return '/', pos + 1
	case 'u':
		if pos+5 <= len(src) {
			var v uint16
			ok := true
			for i := 1; i <= 4; i++ {
				c := src[pos+i]
				var d uint16
				switch {
				case c >= '0' && c <= '9':
					d = uint16(c - '0')
				case c >= 'a' && c <= 'f':
					d = uint16(c - 'a' + 10)
				case c >= 'A' && c <= 'F':
					d = uint16(c - 'A' + 10)
				default:
					ok = false
				}
				v = (v << 4) | d
			}
			if ok && v < 0x80 {
				return byte(v), pos + 5
			}
		}
		return 0xff, pos + 1
	default:
		return 0xff, pos + 1
	}
}

// decodeBlockScalar decodes a single 4-character RFC 4648 base64 block with
// CRLF skipping, JSON escape subset (\r, \n, \/, \uXXXX), strict padding
// validation (pad+nb == 4), and per-write output bounds checks.
// Note: Unlike legacy native/native.h, short padded tails (e.g. "AA=") are
// rejected and CorruptInputError reports the offending byte offset.
func decodeBlockScalar(dst, src []byte, si, di int, tab *[256]uint8, mode int) (int, int, error) {
	n := len(src)
	isRaw := (mode & _MODE_RAW) != 0
	isJSON := (mode & _MODE_JSON) != 0
	var v0 uint32
	nb := 0
	pad := 0

	for si < n && nb < 4 {
		ch := src[si]
		si++
		if isJSON && (ch == '\r' || ch == '\n') {
			return 0, 0, base64.CorruptInputError(si - 1)
		}
		if ch == '\\' && isJSON {
			ch, si = unescapeJSONChar(src, si)
		}
		if ch == '\r' || ch == '\n' {
			continue
		}
		id := tab[ch]
		if id == 0xff {
			if isRaw || ch != '=' || nb < 2 {
				return 0, 0, base64.CorruptInputError(si - 1)
			}
			pad++
			for si < n {
				ch = src[si]
				si++
				if isJSON && (ch == '\r' || ch == '\n') {
					return 0, 0, base64.CorruptInputError(si - 1)
				}
				if ch == '\\' && isJSON {
					ch, si = unescapeJSONChar(src, si)
				}
				if ch == '\r' || ch == '\n' {
					continue
				}
				if ch != '=' {
					return 0, 0, base64.CorruptInputError(si - 1)
				}
				pad++
				if pad+nb > 4 {
					return 0, 0, base64.CorruptInputError(si - 1)
				}
			}
			if pad+nb != 4 {
				return 0, 0, base64.CorruptInputError(n)
			}
			goto emit
		}
		v0 = (v0 << 6) | uint32(id)
		nb++
	}

	if nb == 0 {
		return si, di, nil
	}
	if si >= n && nb != 4 {
		if !isRaw || nb == 1 {
			return 0, 0, base64.CorruptInputError(n)
		}
	}

emit:
	need := nb - 1
	if len(dst)-di < need {
		return 0, 0, base64.CorruptInputError(n)
	}
	v0 <<= 6 * (4 - nb)
	switch nb {
	case 4:
		dst[di+2] = byte(v0)
		fallthrough
	case 3:
		dst[di+1] = byte(v0 >> 8)
		fallthrough
	case 2:
		dst[di+0] = byte(v0 >> 16)
	}
	return si, di + need, nil
}
