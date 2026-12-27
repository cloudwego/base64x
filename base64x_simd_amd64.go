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

//go:build go1.27 && !go1.28 && goexperiment.simd && amd64 && !noasm && !appengine
// +build go1.27,!go1.28,goexperiment.simd,amd64,!noasm,!appengine

package base64x

import (
	"encoding/base64"
	"simd/archsimd"
	"unsafe"
)

// Pure-Go SIMD backend using Go 1.27's simd/archsimd package.
// Under GOEXPERIMENT=simd -tags=purego, this backend eliminates runtime executable
// memory mapping (W^X safe) and drops the github.com/bytedance/sonic/loader dependency.
// Under default GOEXPERIMENT=simd (without -tags=purego), base64x_subr_native_amd64.go
// keeps _subr__b64decode/_subr__b64encode populated for Sonic JIT compatibility.
//
// Runtime dispatch order on amd64:
//   1. AVX-512VBMI (VPERMB / VPERMI2B, 4x unrolled: 192B->256B encode, 256B->192B decode)
//   2. AVX2        (VPSHUFB / VPMADDUBSW / VPMADDWD, 4x unrolled: 96B->128B encode, 128B->96B decode)
//   3. Scalar      (RFC 4648 + CRLF + JSON escape block decoder)
//
// Aliasing contract:
//   - Decode supports in-place decoding (dst and src starting at the same address)
//     because 4-to-3 compression never writes ahead of unread input.
//   - Encode requires non-overlapping dst and src buffers.

var (
	hasAVX512VBMI = archsimd.X86.AVX512VBMI()
	hasAVX2       = archsimd.X86.AVX2()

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

	vbmiEncShuf = func() [64]uint8 {
		var a [64]uint8
		for g := 0; g < 16; g++ {
			a[4*g+0] = uint8(3*g + 1)
			a[4*g+1] = uint8(3*g + 0)
			a[4*g+2] = uint8(3*g + 2)
			a[4*g+3] = uint8(3*g + 1)
		}
		return a
	}()

	vbmiDecPack = func() [64]uint8 {
		var a [64]uint8
		for g := 0; g < 16; g++ {
			a[3*g+0] = uint8(4*g + 2)
			a[3*g+1] = uint8(4*g + 1)
			a[3*g+2] = uint8(4*g + 0)
		}
		return a
	}()

	vbmiDecLUT0Std, vbmiDecLUT1Std = buildVBMIDecLUT(&simdAlphabetStd)
	vbmiDecLUT0URL, vbmiDecLUT1URL = buildVBMIDecLUT(&simdAlphabetURL)

	scalarDecTabStd = buildScalarDecTab(&simdAlphabetStd)
	scalarDecTabURL = buildScalarDecTab(&simdAlphabetURL)

	avx2EncShuf4 = [32]int8{
		5, 4, 6, 5, 8, 7, 9, 8, 11, 10, 12, 11, 14, 13, 15, 14,
		1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10,
	}
	avx2EncLUTStd = [32]uint8{
		71, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 237, 240, 'A', 0, 0,
		71, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 237, 240, 'A', 0, 0,
	}
	avx2EncLUTURL = [32]uint8{
		71, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 239, 32, 'A', 0, 0,
		71, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 239, 32, 'A', 0, 0,
	}
	avx2DecShiftStd = [32]uint8{
		0x00, 0x00, 0x13, 0x04, 0xbf, 0xbf, 0xb9, 0xb9, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0x00, 0x00, 0x13, 0x04, 0xbf, 0xbf, 0xb9, 0xb9, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	}
	avx2DecInvMaskStd = [32]uint8{
		^uint8(0xa8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8),
		^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf0), ^uint8(0x54), ^uint8(0x50), ^uint8(0x50), ^uint8(0x50), ^uint8(0x54),
		^uint8(0xa8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8),
		^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf0), ^uint8(0x54), ^uint8(0x50), ^uint8(0x50), ^uint8(0x50), ^uint8(0x54),
	}
	avx2DecShiftURL = [32]uint8{
		0x00, 0x00, 0x11, 0x04, 0xbf, 0xbf, 0xb9, 0xb9, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0x00, 0x00, 0x11, 0x04, 0xbf, 0xbf, 0xb9, 0xb9, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	}
	avx2DecInvMaskURL = [32]uint8{
		^uint8(0xa8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8),
		^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf0), ^uint8(0x50), ^uint8(0x50), ^uint8(0x54), ^uint8(0x50), ^uint8(0x70),
		^uint8(0xa8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8),
		^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf0), ^uint8(0x50), ^uint8(0x50), ^uint8(0x54), ^uint8(0x50), ^uint8(0x70),
	}
	// Bit 0 is 1 in every byte of avx2DecInvMask{Std,URL}, so setting entries 8..15
	// to 0x01 guarantees any non-ASCII byte (>= 0x80) produces a non-zero error bit.
	avx2DecBits = [32]uint8{
		0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
		0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
	}
	avx2DecPack = [32]int8{
		2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -128, -128, -128, -128,
		2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -128, -128, -128, -128,
	}
	avx2DecPerm = [8]uint32{0, 1, 2, 4, 5, 6, 3, 7}
)

func buildVBMIDecLUT(alpha *[64]uint8) ([64]uint8, [64]uint8) {
	var l0, l1 [64]uint8
	for i := range l0 {
		l0[i] = 0x80
		l1[i] = 0x80
	}
	for i, c := range alpha {
		if c < 64 {
			l0[c] = uint8(i)
		} else {
			l1[c-64] = uint8(i)
		}
	}
	return l0, l1
}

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

func encode(out *[]byte, src []byte, mode int) {
	n := len(src)
	if n == 0 {
		return
	}
	need := Encoding(mode &^ archFlags).EncodedLen(n)
	dst := *out
	start := len(dst)
	dst = dst[:start+need]
	buf := dst[start:]
	url := (mode & _MODE_URL) != 0
	raw := (mode & _MODE_RAW) != 0

	if hasAVX512VBMI {
		encodeAVX512VBMI(buf, src, url, raw)
	} else if hasAVX2 {
		encodeAVX2(buf, src, url, raw)
	} else {
		encodeScalar(buf, src, url, raw)
	}
	*out = dst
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

func encodeAVX512VBMI(dst, src []byte, url, raw bool) {
	n := len(src)
	if n < 12 {
		encodeScalar(dst, src, url, raw)
		return
	}
	alpha := &simdAlphabetStd
	if url {
		alpha = &simdAlphabetURL
	}
	shufIdx := archsimd.LoadUint8x64Array(&vbmiEncShuf)
	lut := archsimd.LoadUint8x64Array(alpha)
	mask0 := archsimd.BroadcastUint32x16(0x0FC0FC00)
	mul0 := archsimd.BroadcastUint32x16(0x04000040).AsUint16x32()
	mask1 := archsimd.BroadcastUint32x16(0x003F03F0)
	mul1 := archsimd.BroadcastUint32x16(0x01000010).AsUint16x32()

	sp := unsafe.Pointer(&src[0])
	dp := unsafe.Pointer(&dst[0])
	si, di := 0, 0

	// 4x unrolled hot loop: 192 input bytes -> 256 output bytes per iteration.
	for si+208 <= n {
		in0 := archsimd.LoadUint8x64Array((*[64]uint8)(unsafe.Add(sp, si)))
		in1 := archsimd.LoadUint8x64Array((*[64]uint8)(unsafe.Add(sp, si+48)))
		in2 := archsimd.LoadUint8x64Array((*[64]uint8)(unsafe.Add(sp, si+96)))
		in3 := archsimd.LoadUint8x64Array((*[64]uint8)(unsafe.Add(sp, si+144)))
		sh0 := in0.Permute(shufIdx)
		sh1 := in1.Permute(shufIdx)
		sh2 := in2.Permute(shufIdx)
		sh3 := in3.Permute(shufIdx)
		t0 := sh0.AsUint32x16().And(mask0).AsUint16x32().MulHigh(mul0).Or(sh0.AsUint32x16().And(mask1).AsUint16x32().Mul(mul1)).AsUint8x64()
		t1 := sh1.AsUint32x16().And(mask0).AsUint16x32().MulHigh(mul0).Or(sh1.AsUint32x16().And(mask1).AsUint16x32().Mul(mul1)).AsUint8x64()
		t2 := sh2.AsUint32x16().And(mask0).AsUint16x32().MulHigh(mul0).Or(sh2.AsUint32x16().And(mask1).AsUint16x32().Mul(mul1)).AsUint8x64()
		t3 := sh3.AsUint32x16().And(mask0).AsUint16x32().MulHigh(mul0).Or(sh3.AsUint32x16().And(mask1).AsUint16x32().Mul(mul1)).AsUint8x64()
		lut.Permute(t0).StoreArray((*[64]uint8)(unsafe.Add(dp, di)))
		lut.Permute(t1).StoreArray((*[64]uint8)(unsafe.Add(dp, di+64)))
		lut.Permute(t2).StoreArray((*[64]uint8)(unsafe.Add(dp, di+128)))
		lut.Permute(t3).StoreArray((*[64]uint8)(unsafe.Add(dp, di+192)))
		si += 192
		di += 256
	}
	for si+64 <= n {
		in := archsimd.LoadUint8x64Array((*[64]uint8)(unsafe.Add(sp, si)))
		sh := in.Permute(shufIdx)
		t := sh.AsUint32x16().And(mask0).AsUint16x32().MulHigh(mul0).Or(sh.AsUint32x16().And(mask1).AsUint16x32().Mul(mul1)).AsUint8x64()
		lut.Permute(t).StoreArray((*[64]uint8)(unsafe.Add(dp, di)))
		si += 48
		di += 64
	}
	// Safe 48B chunk when 48 <= n-si < 64: copy into stack [64]byte so we never
	// perform an unmasked 64-byte load past len(src) (avoids page-fault at page end).
	if n-si >= 48 {
		var tmp [64]byte
		copy(tmp[:48], src[si:si+48])
		in := archsimd.LoadUint8x64Array(&tmp)
		sh := in.Permute(shufIdx)
		t := sh.AsUint32x16().And(mask0).AsUint16x32().MulHigh(mul0).Or(sh.AsUint32x16().And(mask1).AsUint16x32().Mul(mul1)).AsUint8x64()
		lut.Permute(t).StoreArray((*[64]uint8)(unsafe.Add(dp, di)))
		si += 48
		di += 64
	}
	// Masked vector tail for 12 <= n-si < 48 (4..15 triples -> 16..60 output bytes).
	if rem := n - si; rem >= 12 {
		triples := rem / 3
		inBytes := triples * 3
		outBytes := triples * 4
		var tmp [64]byte
		copy(tmp[:inBytes], src[si:si+inBytes])
		in := archsimd.LoadUint8x64Array(&tmp)
		sh := in.Permute(shufIdx)
		t := sh.AsUint32x16().And(mask0).AsUint16x32().MulHigh(mul0).Or(sh.AsUint32x16().And(mask1).AsUint16x32().Mul(mul1)).AsUint8x64()
		lut.Permute(t).StorePart(dst[di : di+outBytes])
		si += inBytes
		di += outBytes
	}
	if si < n {
		encodeScalar(dst[di:], src[si:], url, raw)
	}
}

func encodeAVX2(dst, src []byte, url, raw bool) {
	n := len(src)
	if n < 36 {
		encodeScalar(dst, src, url, raw)
		return
	}
	lutArr := &avx2EncLUTStd
	if url {
		lutArr = &avx2EncLUTURL
	}
	shuf4 := archsimd.LoadInt8x32Array(&avx2EncShuf4)
	lut := archsimd.LoadUint8x32Array(lutArr)
	mask0 := archsimd.BroadcastUint32x8(0x0FC0FC00)
	mul0 := archsimd.BroadcastUint32x8(0x04000040).AsUint16x16()
	mask1 := archsimd.BroadcastUint32x8(0x003F03F0)
	mul1 := archsimd.BroadcastUint32x8(0x01000010).AsUint16x16()
	c51 := archsimd.BroadcastUint8x32(51)
	c26 := archsimd.BroadcastUint8x32(26)
	c13 := archsimd.BroadcastUint8x32(13)

	// Encode first 6 bytes so si >= 4 for overlapping (si-4) 32-byte loads.
	encodeScalar(dst[0:8], src[0:6], url, raw)
	sp := unsafe.Pointer(&src[0])
	dp := unsafe.Pointer(&dst[0])
	si, di := 6, 8

	// 4x unrolled hot loop: 96 input bytes -> 128 output bytes per iteration.
	for si+100 <= n {
		in0 := archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Add(sp, si-4)))
		in1 := archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Add(sp, si+20)))
		in2 := archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Add(sp, si+44)))
		in3 := archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Add(sp, si+68)))
		sh0 := in0.PermuteOrZeroGrouped(shuf4)
		sh1 := in1.PermuteOrZeroGrouped(shuf4)
		sh2 := in2.PermuteOrZeroGrouped(shuf4)
		sh3 := in3.PermuteOrZeroGrouped(shuf4)
		idx0 := sh0.AsUint32x8().And(mask0).AsUint16x16().MulHigh(mul0).Or(sh0.AsUint32x8().And(mask1).AsUint16x16().Mul(mul1)).AsUint8x32()
		idx1 := sh1.AsUint32x8().And(mask0).AsUint16x16().MulHigh(mul0).Or(sh1.AsUint32x8().And(mask1).AsUint16x16().Mul(mul1)).AsUint8x32()
		idx2 := sh2.AsUint32x8().And(mask0).AsUint16x16().MulHigh(mul0).Or(sh2.AsUint32x8().And(mask1).AsUint16x16().Mul(mul1)).AsUint8x32()
		idx3 := sh3.AsUint32x8().And(mask0).AsUint16x16().MulHigh(mul0).Or(sh3.AsUint32x8().And(mask1).AsUint16x16().Mul(mul1)).AsUint8x32()
		res0 := idx0.SubSaturated(c51).Add(idx0.Less(c26).ToInt8x32().AsUint8x32().And(c13))
		res1 := idx1.SubSaturated(c51).Add(idx1.Less(c26).ToInt8x32().AsUint8x32().And(c13))
		res2 := idx2.SubSaturated(c51).Add(idx2.Less(c26).ToInt8x32().AsUint8x32().And(c13))
		res3 := idx3.SubSaturated(c51).Add(idx3.Less(c26).ToInt8x32().AsUint8x32().And(c13))
		idx0.Add(lut.PermuteOrZeroGrouped(res0.AsInt8x32())).StoreArray((*[32]uint8)(unsafe.Add(dp, di)))
		idx1.Add(lut.PermuteOrZeroGrouped(res1.AsInt8x32())).StoreArray((*[32]uint8)(unsafe.Add(dp, di+32)))
		idx2.Add(lut.PermuteOrZeroGrouped(res2.AsInt8x32())).StoreArray((*[32]uint8)(unsafe.Add(dp, di+64)))
		idx3.Add(lut.PermuteOrZeroGrouped(res3.AsInt8x32())).StoreArray((*[32]uint8)(unsafe.Add(dp, di+96)))
		si += 96
		di += 128
	}
	for si+28 <= n {
		in := archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Add(sp, si-4)))
		sh := in.PermuteOrZeroGrouped(shuf4)
		idx := sh.AsUint32x8().And(mask0).AsUint16x16().MulHigh(mul0).Or(sh.AsUint32x8().And(mask1).AsUint16x16().Mul(mul1)).AsUint8x32()
		res := idx.SubSaturated(c51).Add(idx.Less(c26).ToInt8x32().AsUint8x32().And(c13))
		idx.Add(lut.PermuteOrZeroGrouped(res.AsInt8x32())).StoreArray((*[32]uint8)(unsafe.Add(dp, di)))
		si += 24
		di += 32
	}
	if si < n {
		encodeScalar(dst[di:], src[si:], url, raw)
	}
}

func decode(out *[]byte, src []byte, mode int) (int, error) {
	if len(src) == 0 {
		return 0, nil
	}
	dst := *out
	start := len(dst)
	need := Encoding(mode).DecodedLen(len(src))
	avail := cap(dst) - start
	if avail > need {
		avail = need
	}
	buf := dst[start : start+avail : start+avail]

	var n int
	var err error
	if hasAVX512VBMI {
		n, err = decodeAVX512VBMI(buf, src, mode)
	} else if hasAVX2 {
		n, err = decodeAVX2(buf, src, mode)
	} else {
		n, err = decodeScalar(buf, src, mode)
	}
	if err != nil {
		return 0, err
	}
	*out = dst[:start+n]
	return n, nil
}

func decodeAVX512VBMI(dst, src []byte, mode int) (int, error) {
	n := len(src)
	dn := len(dst)
	if n < 16 || dn < 12 {
		return decodeScalar(dst, src, mode)
	}
	l0Arr, l1Arr := &vbmiDecLUT0Std, &vbmiDecLUT1Std
	tab := &scalarDecTabStd
	if (mode & _MODE_URL) != 0 {
		l0Arr, l1Arr = &vbmiDecLUT0URL, &vbmiDecLUT1URL
		tab = &scalarDecTabURL
	}
	lut0 := archsimd.LoadUint8x64Array(l0Arr)
	lut1 := archsimd.LoadUint8x64Array(l1Arr)
	packIdx := archsimd.LoadUint8x64Array(&vbmiDecPack)
	madd1 := archsimd.BroadcastUint32x16(0x01400140).AsInt8x64()
	madd2 := archsimd.BroadcastUint32x16(0x00011000).AsInt16x32()
	zero := archsimd.BroadcastInt8x64(0)

	sp := unsafe.Pointer(&src[0])
	dp := unsafe.Pointer(&dst[0])
	si, di := 0, 0

	for {
		// 4x unrolled hot loop: 256 input bytes -> 192 output bytes.
		for si+256 <= n && di+208 <= dn {
			in0 := archsimd.LoadUint8x64Array((*[64]uint8)(unsafe.Add(sp, si)))
			in1 := archsimd.LoadUint8x64Array((*[64]uint8)(unsafe.Add(sp, si+64)))
			in2 := archsimd.LoadUint8x64Array((*[64]uint8)(unsafe.Add(sp, si+128)))
			in3 := archsimd.LoadUint8x64Array((*[64]uint8)(unsafe.Add(sp, si+192)))
			v0 := lut0.ConcatPermute(lut1, in0)
			v1 := lut0.ConcatPermute(lut1, in1)
			v2 := lut0.ConcatPermute(lut1, in2)
			v3 := lut0.ConcatPermute(lut1, in3)
			err01 := v0.Or(in0).Or(v1.Or(in1))
			err23 := v2.Or(in2).Or(v3.Or(in3))
			if err01.Or(err23).AsInt8x64().Less(zero).ToBits() != 0 {
				break
			}
			p0 := v0.DotProductPairsSaturated(madd1).DotProductPairs(madd2).AsUint8x64().Permute(packIdx)
			p1 := v1.DotProductPairsSaturated(madd1).DotProductPairs(madd2).AsUint8x64().Permute(packIdx)
			p2 := v2.DotProductPairsSaturated(madd1).DotProductPairs(madd2).AsUint8x64().Permute(packIdx)
			p3 := v3.DotProductPairsSaturated(madd1).DotProductPairs(madd2).AsUint8x64().Permute(packIdx)
			p0.StoreArray((*[64]uint8)(unsafe.Add(dp, di)))
			p1.StoreArray((*[64]uint8)(unsafe.Add(dp, di+48)))
			p2.StoreArray((*[64]uint8)(unsafe.Add(dp, di+96)))
			p3.StoreArray((*[64]uint8)(unsafe.Add(dp, di+144)))
			si += 256
			di += 192
		}
		// Single 64B vector step: also handles the 64B chunk that caused a 4x break.
		hitSpecial := false
		for si+64 <= n && di+64 <= dn {
			in := archsimd.LoadUint8x64Array((*[64]uint8)(unsafe.Add(sp, si)))
			v := lut0.ConcatPermute(lut1, in)
			if v.Or(in).AsInt8x64().Less(zero).ToBits() != 0 {
				hitSpecial = true
				break
			}
			p := v.DotProductPairsSaturated(madd1).DotProductPairs(madd2).AsUint8x64().Permute(packIdx)
			p.StoreArray((*[64]uint8)(unsafe.Add(dp, di)))
			si += 64
			di += 48
		}
		if !hitSpecial {
			break
		}
		// Consume one 4-char block (skipping \r/\n/JSON escapes or handling '=' padding),
		// then resume the SIMD loop if more data remains.
		var err error
		si, di, err = decodeBlockScalar(dst, src, si, di, tab, mode)
		if err != nil {
			return 0, err
		}
		if si >= n {
			return di, nil
		}
	}

	// Masked 64B->48B chunk when 48 <= dn-di < 64.
	if si+64 <= n && di+48 <= dn {
		in := archsimd.LoadUint8x64Array((*[64]uint8)(unsafe.Add(sp, si)))
		v := lut0.ConcatPermute(lut1, in)
		if v.Or(in).AsInt8x64().Less(zero).ToBits() == 0 {
			p := v.DotProductPairsSaturated(madd1).DotProductPairs(madd2).AsUint8x64().Permute(packIdx)
			p.StorePart(dst[di : di+48])
			si += 64
			di += 48
		}
	}

	// Masked vector tail for 16 <= n-si < 64 (exclude final 4-byte padded block if '=' present).
	if rem := n - si; rem >= 16 && rem < 64 {
		eff := rem
		if src[n-1] == '=' {
			eff -= 4
		}
		blocks := eff / 4
		if blocks >= 3 {
			inBytes := blocks * 4
			outBytes := blocks * 3
			if di+outBytes <= dn {
				var tmp [64]byte
				copy(tmp[:inBytes], src[si:si+inBytes])
				in := archsimd.LoadUint8x64Array(&tmp)
				v := lut0.ConcatPermute(lut1, in)
				m := archsimd.Mask8x64FromBits((uint64(1) << uint(inBytes)) - 1)
				if v.Or(in).AsInt8x64().Less(zero).And(m).ToBits() == 0 {
					p := v.DotProductPairsSaturated(madd1).DotProductPairs(madd2).AsUint8x64().Permute(packIdx)
					p.StorePart(dst[di : di+outBytes])
					si += inBytes
					di += outBytes
				}
			}
		}
	}

	return decodeScalarFrom(dst, src, si, di, tab, mode)
}

func decodeAVX2(dst, src []byte, mode int) (int, error) {
	n := len(src)
	dn := len(dst)
	if n < 32 || dn < 32 {
		return decodeScalar(dst, src, mode)
	}
	stArr, invMtArr := &avx2DecShiftStd, &avx2DecInvMaskStd
	etVal, deltaVal := uint8(0x2f), uint8(0xfd) // 0x10 - 0x13 = -3 (mod 256)
	tab := &scalarDecTabStd
	if (mode & _MODE_URL) != 0 {
		stArr, invMtArr = &avx2DecShiftURL, &avx2DecInvMaskURL
		etVal, deltaVal = uint8(0x5f), uint8(0x21) // 0xe0 - 0xbf = +33 (mod 256)
		tab = &scalarDecTabURL
	}
	st := archsimd.LoadUint8x32Array(stArr)
	invMt := archsimd.LoadUint8x32Array(invMtArr)
	bt := archsimd.LoadUint8x32Array(&avx2DecBits)
	pt := archsimd.LoadInt8x32Array(&avx2DecPack)
	perm := archsimd.LoadUint32x8Array(&avx2DecPerm)
	et := archsimd.BroadcastUint8x32(etVal)
	delta := archsimd.BroadcastUint8x32(deltaVal)
	c0f := archsimd.BroadcastUint8x32(0x0f)
	zero := archsimd.BroadcastUint8x32(0)
	madd1 := archsimd.BroadcastUint32x8(0x01400140).AsInt8x32()
	madd2 := archsimd.BroadcastUint32x8(0x00011000).AsInt16x16()

	sp := unsafe.Pointer(&src[0])
	dp := unsafe.Pointer(&dst[0])
	si, di := 0, 0

	for {
		// 4x unrolled hot loop: 128 input bytes -> 96 output bytes, single error check per 128B.
		for si+128 <= n && di+104 <= dn {
			v0 := archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Add(sp, si)))
			v1 := archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Add(sp, si+32)))
			v2 := archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Add(sp, si+64)))
			v3 := archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Add(sp, si+96)))

			vl0 := v0.And(c0f).AsInt8x32()
			vh0 := v0.AsUint32x8().ShiftAllRight(4).AsUint8x32().And(c0f).AsInt8x32()
			vl1 := v1.And(c0f).AsInt8x32()
			vh1 := v1.AsUint32x8().ShiftAllRight(4).AsUint8x32().And(c0f).AsInt8x32()
			vl2 := v2.And(c0f).AsInt8x32()
			vh2 := v2.AsUint32x8().ShiftAllRight(4).AsUint8x32().And(c0f).AsInt8x32()
			vl3 := v3.And(c0f).AsInt8x32()
			vh3 := v3.AsUint32x8().ShiftAllRight(4).AsUint8x32().And(c0f).AsInt8x32()

			e01 := invMt.PermuteOrZeroGrouped(vl0).And(bt.PermuteOrZeroGrouped(vh0)).
				Or(invMt.PermuteOrZeroGrouped(vl1).And(bt.PermuteOrZeroGrouped(vh1)))
			e23 := invMt.PermuteOrZeroGrouped(vl2).And(bt.PermuteOrZeroGrouped(vh2)).
				Or(invMt.PermuteOrZeroGrouped(vl3).And(bt.PermuteOrZeroGrouped(vh3)))
			if e01.Or(e23).NotEqual(zero).ToBits() != 0 {
				break
			}

			s0 := v0.Add(st.PermuteOrZeroGrouped(vh0)).Add(v0.Equal(et).ToInt8x32().AsUint8x32().And(delta))
			s1 := v1.Add(st.PermuteOrZeroGrouped(vh1)).Add(v1.Equal(et).ToInt8x32().AsUint8x32().And(delta))
			s2 := v2.Add(st.PermuteOrZeroGrouped(vh2)).Add(v2.Equal(et).ToInt8x32().AsUint8x32().And(delta))
			s3 := v3.Add(st.PermuteOrZeroGrouped(vh3)).Add(v3.Equal(et).ToInt8x32().AsUint8x32().And(delta))

			r0 := s0.DotProductPairsSaturated(madd1).DotProductPairs(madd2).AsUint8x32().PermuteOrZeroGrouped(pt).AsUint32x8().Permute(perm).AsUint8x32()
			r1 := s1.DotProductPairsSaturated(madd1).DotProductPairs(madd2).AsUint8x32().PermuteOrZeroGrouped(pt).AsUint32x8().Permute(perm).AsUint8x32()
			r2 := s2.DotProductPairsSaturated(madd1).DotProductPairs(madd2).AsUint8x32().PermuteOrZeroGrouped(pt).AsUint32x8().Permute(perm).AsUint8x32()
			r3 := s3.DotProductPairsSaturated(madd1).DotProductPairs(madd2).AsUint8x32().PermuteOrZeroGrouped(pt).AsUint32x8().Permute(perm).AsUint8x32()

			r0.StoreArray((*[32]uint8)(unsafe.Add(dp, di)))
			r1.StoreArray((*[32]uint8)(unsafe.Add(dp, di+24)))
			r2.StoreArray((*[32]uint8)(unsafe.Add(dp, di+48)))
			r3.StoreArray((*[32]uint8)(unsafe.Add(dp, di+72)))
			si += 128
			di += 96
		}
		hitSpecial := false
		for si+32 <= n && di+32 <= dn {
			v0 := archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Add(sp, si)))
			vl := v0.And(c0f).AsInt8x32()
			vh := v0.AsUint32x8().ShiftAllRight(4).AsUint8x32().And(c0f).AsInt8x32()
			if invMt.PermuteOrZeroGrouped(vl).And(bt.PermuteOrZeroGrouped(vh)).NotEqual(zero).ToBits() != 0 {
				hitSpecial = true
				break
			}
			s := v0.Add(st.PermuteOrZeroGrouped(vh)).Add(v0.Equal(et).ToInt8x32().AsUint8x32().And(delta))
			r := s.DotProductPairsSaturated(madd1).DotProductPairs(madd2).AsUint8x32().PermuteOrZeroGrouped(pt).AsUint32x8().Permute(perm).AsUint8x32()
			r.StoreArray((*[32]uint8)(unsafe.Add(dp, di)))
			si += 32
			di += 24
		}
		if !hitSpecial {
			break
		}
		var err error
		si, di, err = decodeBlockScalar(dst, src, si, di, tab, mode)
		if err != nil {
			return 0, err
		}
		if si >= n {
			return di, nil
		}
	}

	return decodeScalarFrom(dst, src, si, di, tab, mode)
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
// rejected and CorruptInputError reports the exact offending byte offset.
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
