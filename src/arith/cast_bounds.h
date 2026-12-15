/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

#ifndef TVM_ARITH_CAST_BOUNDS_H_
#define TVM_ARITH_CAST_BOUNDS_H_

#include <tvm/arith/analyzer.h>

#include <cstdint>

namespace tvm {
namespace arith {

// Boolean casts map nonzero values to true and have the target range [0, 1].
inline bool IntegerCastCanWrap(DataType from, DataType to) {
  if (!(from.is_int() || from.is_uint()) || !(to.is_int() || to.is_uint() || to.is_bool())) {
    return false;
  }
  if (to.is_bool()) return true;
  if (from.is_int() && to.is_uint()) return true;
  return from.bits() > to.bits() || (from.is_uint() && to.is_int() && from.bits() == to.bits());
}

// An infinite endpoint is not evidence that a narrowing cast fits. In
// particular, the upper half of uint64 is represented by kPosInf.
inline bool FitsCastRange(DataType to, int64_t lo, int64_t hi) {
  if (to.is_bool()) return lo >= 0 && hi <= 1;
  if (to.is_uint() && lo < 0) return false;
  if (hi == ConstIntBound::kPosInf || lo == ConstIntBound::kNegInf) return false;
  int bits = to.bits() - static_cast<int>(to.is_int());
  if (bits >= 63) return true;
  int64_t limit = int64_t{1} << bits;
  return lo >= -limit && hi < limit;
}

}  // namespace arith
}  // namespace tvm
#endif  // TVM_ARITH_CAST_BOUNDS_H_
