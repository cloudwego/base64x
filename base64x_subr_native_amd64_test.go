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

//go:build (!go1.27 || !goexperiment.simd || !purego) && amd64 && !noasm && !appengine
// +build !go1.27 !goexperiment.simd !purego
// +build amd64
// +build !noasm
// +build !appengine

package base64x

import "testing"

// TestSubrCompatibilityNonZero verifies that Sonic JIT linkname symbols remain
// populated with valid native subroutine addresses unless explicitly opted out
// via -tags purego, -tags noasm, or -tags appengine.
func TestSubrCompatibilityNonZero(t *testing.T) {
	if _subr__b64decode == 0 || _subr__b64encode == 0 {
		t.Fatalf("expected non-zero Sonic JIT subr symbols, got decode=%#x encode=%#x", _subr__b64decode, _subr__b64encode)
	}
}
