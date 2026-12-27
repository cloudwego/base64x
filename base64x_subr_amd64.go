// Copyright 2024 CloudWeGo Authors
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

//go:build amd64
// +build amd64

package base64x

// HACK: maintain these only to prevent breakchange, because sonic-go linkname these.
// On Go 1.28+ amd64, base64x defaults to the pure-Go simd/archsimd backend without
// importing sonic/loader, so these remain zero (matching sonic-go's !go1.28 JIT gate).
var (
	_subr__b64decode uintptr
	_subr__b64encode uintptr
)
