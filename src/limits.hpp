#pragma once
// Input checks shared by every backend. Internal: not part of the public API.
#include <sw/sw.hpp>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace sw::detail {
inline void require_encoded(SequenceView sequence) {
  for (Base base : sequence)
    if (base < 0 || base > 4) throw std::invalid_argument("Encoded DNA must contain 0..4");
}

// Every DP value is bounded by (n + m) * max|parameter|. Keep that inside int32, with a
// factor of 4 as headroom for the -infinity sentinel arithmetic of sw::scalar.
inline void require_int32_scores(std::size_t n, std::size_t m, Scoring p, const char* backend) {
  std::int64_t magnitude = 1;
  for (std::int64_t value : {p.match, p.mismatch, p.gap_open, p.gap_extend})
    magnitude = std::max(magnitude, std::abs(value));
  const auto limit = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max() / (4 * magnitude));
  if (n > limit || m > limit - n)
    throw std::length_error(std::string("Alignment exceeds ") + backend + " score range");
}
} // namespace sw::detail
