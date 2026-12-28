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

//go:build go1.28 && arm64 && !noasm && !appengine

package base64x

import (
	"simd/archsimd"
	"unsafe"
)

// Pure-Go ARM64 NEON SIMD backend using Go 1.28's default-enabled simd/archsimd.
// Enabled by default on Go 1.28+ arm64 with zero GOEXPERIMENT flags and zero
// external dependencies.
//
// Runtime dispatch:
//   1. NEON   (VTBL / SHL / USHR, 4x unrolled: 48B->64B encode, 64B->48B decode)
//   2. Scalar (RFC 4648 + CRLF + JSON escape block decoder)
//
// Aliasing contract:
//   - Decode supports in-place decoding (dst and src starting at the same address).
//   - Encode requires non-overlapping dst and src buffers.

var (
	// NEON is mandatory on all arm64 CPUs; kept as a var for scalar-tier testing.
	hasNEON = true

	neonEncShuf = [16]uint8{
		1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10,
	}
	neonEncLUTStd = [16]uint8{
		71, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 237, 240, 'A', 0, 0,
	}
	neonEncLUTURL = [16]uint8{
		71, 252, 252, 252, 252, 252, 252, 252, 252, 252, 252, 239, 32, 'A', 0, 0,
	}

	neonDecShiftStd = [16]uint8{
		0x00, 0x00, 0x13, 0x04, 0xbf, 0xbf, 0xb9, 0xb9, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	}
	neonDecShiftURL = [16]uint8{
		0x00, 0x00, 0x11, 0x04, 0xbf, 0xbf, 0xb9, 0xb9, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	}
	neonDecInvMaskStd = [16]uint8{
		^uint8(0xa8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8),
		^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf0), ^uint8(0x54), ^uint8(0x50), ^uint8(0x50), ^uint8(0x50), ^uint8(0x54),
	}
	neonDecInvMaskURL = [16]uint8{
		^uint8(0xa8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf8),
		^uint8(0xf8), ^uint8(0xf8), ^uint8(0xf0), ^uint8(0x50), ^uint8(0x50), ^uint8(0x54), ^uint8(0x50), ^uint8(0x70),
	}
	neonDecBits = [16]uint8{
		0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
	}
	neonDecPack = [16]uint8{
		2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, 255, 255, 255, 255,
	}
)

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

	if hasNEON {
		encodeNEON(buf, src, url, raw)
	} else {
		encodeScalar(buf, src, url, raw)
	}
	*out = dst
}

func encodeNEON(dst, src []byte, url, raw bool) {
	n := len(src)
	if n < 12 {
		encodeScalar(dst, src, url, raw)
		return
	}
	lutArr := &neonEncLUTStd
	if url {
		lutArr = &neonEncLUTURL
	}
	shuf := archsimd.LoadUint8x16Array(&neonEncShuf)
	lut := archsimd.LoadUint8x16Array(lutArr)
	mask0Lo := archsimd.BroadcastUint32x4(0x0000FC00)
	mask0Hi := archsimd.BroadcastUint32x4(0x0FC00000)
	mask1 := archsimd.BroadcastUint32x4(0x003F03F0)
	mul1 := archsimd.BroadcastUint32x4(0x01000010).ReshapeToUint16s()
	c51 := archsimd.BroadcastUint8x16(51)
	c26 := archsimd.BroadcastUint8x16(26)
	c13 := archsimd.BroadcastUint8x16(13)

	sp := unsafe.Pointer(&src[0])
	dp := unsafe.Pointer(&dst[0])
	si, di := 0, 0

	// 4x unrolled hot loop: 48 input bytes -> 64 output bytes.
	// Guard si+52 <= n ensures the 4th 16-byte load at si+36 reads at most si+52 <= n.
	for si+52 <= n {
		in0 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(sp, si)))
		in1 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(sp, si+12)))
		in2 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(sp, si+24)))
		in3 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(sp, si+36)))

		sh0 := in0.LookupOrZero(shuf).ReshapeToUint32s()
		sh1 := in1.LookupOrZero(shuf).ReshapeToUint32s()
		sh2 := in2.LookupOrZero(shuf).ReshapeToUint32s()
		sh3 := in3.LookupOrZero(shuf).ReshapeToUint32s()

		idx0 := sh0.And(mask0Lo).ShiftAllRight(10).Or(sh0.And(mask0Hi).ShiftAllRight(6)).Or(sh0.And(mask1).ReshapeToUint16s().Mul(mul1).ReshapeToUint32s()).ReshapeToUint8s()
		idx1 := sh1.And(mask0Lo).ShiftAllRight(10).Or(sh1.And(mask0Hi).ShiftAllRight(6)).Or(sh1.And(mask1).ReshapeToUint16s().Mul(mul1).ReshapeToUint32s()).ReshapeToUint8s()
		idx2 := sh2.And(mask0Lo).ShiftAllRight(10).Or(sh2.And(mask0Hi).ShiftAllRight(6)).Or(sh2.And(mask1).ReshapeToUint16s().Mul(mul1).ReshapeToUint32s()).ReshapeToUint8s()
		idx3 := sh3.And(mask0Lo).ShiftAllRight(10).Or(sh3.And(mask0Hi).ShiftAllRight(6)).Or(sh3.And(mask1).ReshapeToUint16s().Mul(mul1).ReshapeToUint32s()).ReshapeToUint8s()

		res0 := idx0.SubSaturated(c51).Add(idx0.Less(c26).ToInt8x16().ToBits().And(c13))
		res1 := idx1.SubSaturated(c51).Add(idx1.Less(c26).ToInt8x16().ToBits().And(c13))
		res2 := idx2.SubSaturated(c51).Add(idx2.Less(c26).ToInt8x16().ToBits().And(c13))
		res3 := idx3.SubSaturated(c51).Add(idx3.Less(c26).ToInt8x16().ToBits().And(c13))

		idx0.Add(lut.LookupOrZero(res0)).StoreArray((*[16]uint8)(unsafe.Add(dp, di)))
		idx1.Add(lut.LookupOrZero(res1)).StoreArray((*[16]uint8)(unsafe.Add(dp, di+16)))
		idx2.Add(lut.LookupOrZero(res2)).StoreArray((*[16]uint8)(unsafe.Add(dp, di+32)))
		idx3.Add(lut.LookupOrZero(res3)).StoreArray((*[16]uint8)(unsafe.Add(dp, di+48)))
		si += 48
		di += 64
	}
	for si+16 <= n {
		in := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(sp, si)))
		sh := in.LookupOrZero(shuf).ReshapeToUint32s()
		idx := sh.And(mask0Lo).ShiftAllRight(10).Or(sh.And(mask0Hi).ShiftAllRight(6)).Or(sh.And(mask1).ReshapeToUint16s().Mul(mul1).ReshapeToUint32s()).ReshapeToUint8s()
		res := idx.SubSaturated(c51).Add(idx.Less(c26).ToInt8x16().ToBits().And(c13))
		idx.Add(lut.LookupOrZero(res)).StoreArray((*[16]uint8)(unsafe.Add(dp, di)))
		si += 12
		di += 16
	}
	// Safe 12B chunk when 12 <= n-si < 16 using stack [16]byte (no OOB read).
	if n-si >= 12 {
		var tmp [16]byte
		copy(tmp[:12], src[si:si+12])
		in := archsimd.LoadUint8x16Array(&tmp)
		sh := in.LookupOrZero(shuf).ReshapeToUint32s()
		idx := sh.And(mask0Lo).ShiftAllRight(10).Or(sh.And(mask0Hi).ShiftAllRight(6)).Or(sh.And(mask1).ReshapeToUint16s().Mul(mul1).ReshapeToUint32s()).ReshapeToUint8s()
		res := idx.SubSaturated(c51).Add(idx.Less(c26).ToInt8x16().ToBits().And(c13))
		idx.Add(lut.LookupOrZero(res)).StoreArray((*[16]uint8)(unsafe.Add(dp, di)))
		si += 12
		di += 16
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
	if hasNEON {
		n, err = decodeNEON(buf, src, mode)
	} else {
		n, err = decodeScalar(buf, src, mode)
	}
	if err != nil {
		return 0, err
	}
	*out = dst[:start+n]
	return n, nil
}

func decodeNEON(dst, src []byte, mode int) (int, error) {
	n := len(src)
	dn := len(dst)
	if n < 16 || dn < 12 {
		return decodeScalar(dst, src, mode)
	}
	stArr, invMtArr := &neonDecShiftStd, &neonDecInvMaskStd
	etVal, deltaVal := uint8(0x2f), uint8(0xfd) // 0x10 - 0x13 = -3 (mod 256)
	tab := &scalarDecTabStd
	if (mode & _MODE_URL) != 0 {
		stArr, invMtArr = &neonDecShiftURL, &neonDecInvMaskURL
		etVal, deltaVal = uint8(0x5f), uint8(0x21) // 0xe0 - 0xbf = +33 (mod 256)
		tab = &scalarDecTabURL
	}
	st := archsimd.LoadUint8x16Array(stArr)
	invMt := archsimd.LoadUint8x16Array(invMtArr)
	bt := archsimd.LoadUint8x16Array(&neonDecBits)
	packShuf := archsimd.LoadUint8x16Array(&neonDecPack)
	et := archsimd.BroadcastUint8x16(etVal)
	delta := archsimd.BroadcastUint8x16(deltaVal)
	c0f := archsimd.BroadcastUint8x16(0x0f)
	zero := archsimd.BroadcastUint8x16(0)
	pMask0 := archsimd.BroadcastUint32x4(0x0000003F)
	pMask1 := archsimd.BroadcastUint32x4(0x00003F00)
	pMask2 := archsimd.BroadcastUint32x4(0x003F0000)

	sp := unsafe.Pointer(&src[0])
	dp := unsafe.Pointer(&dst[0])
	si, di := 0, 0

	for {
		// 4x unrolled hot loop: 64 input bytes -> 48 output bytes.
		// Guard di+52 <= dn ensures the 4th 16-byte store at di+36 stays within dn.
		for si+64 <= n && di+52 <= dn {
			v0 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(sp, si)))
			v1 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(sp, si+16)))
			v2 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(sp, si+32)))
			v3 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(sp, si+48)))

			vl0, vh0 := v0.And(c0f), v0.ShiftAllRight(4)
			vl1, vh1 := v1.And(c0f), v1.ShiftAllRight(4)
			vl2, vh2 := v2.And(c0f), v2.ShiftAllRight(4)
			vl3, vh3 := v3.And(c0f), v3.ShiftAllRight(4)

			e01 := invMt.LookupOrZero(vl0).And(bt.LookupOrZero(vh0)).
				Or(invMt.LookupOrZero(vl1).And(bt.LookupOrZero(vh1)))
			e23 := invMt.LookupOrZero(vl2).And(bt.LookupOrZero(vh2)).
				Or(invMt.LookupOrZero(vl3).And(bt.LookupOrZero(vh3)))
			if e01.Or(e23).NotEqual(zero).Any() {
				break
			}

			s0 := v0.Add(st.LookupOrZero(vh0)).Add(v0.Equal(et).ToInt8x16().ToBits().And(delta)).ReshapeToUint32s()
			s1 := v1.Add(st.LookupOrZero(vh1)).Add(v1.Equal(et).ToInt8x16().ToBits().And(delta)).ReshapeToUint32s()
			s2 := v2.Add(st.LookupOrZero(vh2)).Add(v2.Equal(et).ToInt8x16().ToBits().And(delta)).ReshapeToUint32s()
			s3 := v3.Add(st.LookupOrZero(vh3)).Add(v3.Equal(et).ToInt8x16().ToBits().And(delta)).ReshapeToUint32s()

			r0 := s0.And(pMask0).ShiftAllLeft(18).Or(s0.And(pMask1).ShiftAllLeft(4)).Or(s0.And(pMask2).ShiftAllRight(10)).Or(s0.ShiftAllRight(24)).ReshapeToUint8s().LookupOrZero(packShuf)
			r1 := s1.And(pMask0).ShiftAllLeft(18).Or(s1.And(pMask1).ShiftAllLeft(4)).Or(s1.And(pMask2).ShiftAllRight(10)).Or(s1.ShiftAllRight(24)).ReshapeToUint8s().LookupOrZero(packShuf)
			r2 := s2.And(pMask0).ShiftAllLeft(18).Or(s2.And(pMask1).ShiftAllLeft(4)).Or(s2.And(pMask2).ShiftAllRight(10)).Or(s2.ShiftAllRight(24)).ReshapeToUint8s().LookupOrZero(packShuf)
			r3 := s3.And(pMask0).ShiftAllLeft(18).Or(s3.And(pMask1).ShiftAllLeft(4)).Or(s3.And(pMask2).ShiftAllRight(10)).Or(s3.ShiftAllRight(24)).ReshapeToUint8s().LookupOrZero(packShuf)

			r0.StoreArray((*[16]uint8)(unsafe.Add(dp, di)))
			r1.StoreArray((*[16]uint8)(unsafe.Add(dp, di+12)))
			r2.StoreArray((*[16]uint8)(unsafe.Add(dp, di+24)))
			r3.StoreArray((*[16]uint8)(unsafe.Add(dp, di+36)))
			si += 64
			di += 48
		}
		hitSpecial := false
		for si+16 <= n && di+16 <= dn {
			v0 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(sp, si)))
			vl, vh := v0.And(c0f), v0.ShiftAllRight(4)
			if invMt.LookupOrZero(vl).And(bt.LookupOrZero(vh)).NotEqual(zero).Any() {
				hitSpecial = true
				break
			}
			s := v0.Add(st.LookupOrZero(vh)).Add(v0.Equal(et).ToInt8x16().ToBits().And(delta)).ReshapeToUint32s()
			r := s.And(pMask0).ShiftAllLeft(18).Or(s.And(pMask1).ShiftAllLeft(4)).Or(s.And(pMask2).ShiftAllRight(10)).Or(s.ShiftAllRight(24)).ReshapeToUint8s().LookupOrZero(packShuf)
			r.StoreArray((*[16]uint8)(unsafe.Add(dp, di)))
			si += 16
			di += 12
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

	// Safe 16B->12B tail when 12 <= dn-di < 16 using StorePart (no wide-store overwrite).
	if si+16 <= n && di+12 <= dn {
		v0 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Add(sp, si)))
		vl, vh := v0.And(c0f), v0.ShiftAllRight(4)
		if invMt.LookupOrZero(vl).And(bt.LookupOrZero(vh)).NotEqual(zero).None() {
			s := v0.Add(st.LookupOrZero(vh)).Add(v0.Equal(et).ToInt8x16().ToBits().And(delta)).ReshapeToUint32s()
			r := s.And(pMask0).ShiftAllLeft(18).Or(s.And(pMask1).ShiftAllLeft(4)).Or(s.And(pMask2).ShiftAllRight(10)).Or(s.ShiftAllRight(24)).ReshapeToUint8s().LookupOrZero(packShuf)
			r.StorePart(dst[di : di+12])
			si += 16
			di += 12
		}
	}

	return decodeScalarFrom(dst, src, si, di, tab, mode)
}
