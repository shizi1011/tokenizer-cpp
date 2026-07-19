#pragma once

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <utility>
#include <vector>

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

static const char *GPT4_PATTERN =
    "'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|\\p{N}{1,3}| "
    "?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+";

static const size_t MAX_NUM_THREADS = 4;
static const size_t BUFFER_LINES = 8192;

// struct Pair {
//   uint32_t first;
//   uint32_t second;
//   bool operator==(const Pair &other) const {
//     return first == other.first && second == other.second;
//   }
//   bool operator>(const Pair &other) const {
//     if (first != other.first) {
//       return first > other.first;
//     }
//     return second > other.second;
//   }
// };

using Pair = std::pair<uint32_t, uint32_t>;

struct PairHash {
  size_t operator()(const Pair &p) const {
    return (static_cast<uint64_t>(p.first) << 32) | p.second;
  }
};

using Deltas = std::pair<Pair, int32_t>;

struct Word {
  std::vector<uint32_t> ids;

  std::vector<Deltas> merge_pair(Pair pair, uint32_t new_id) {
    uint32_t first = pair.first;
    uint32_t second = pair.second;
    size_t n = ids.size();
    if (n < 2)
      return std::vector<Deltas>{};

    std::vector<uint32_t> out;
    out.reserve(n);
    std::vector<Deltas> deltas;

    size_t i = 0;
    while (i < n) {
      if (i + 1 < n && ids[i] == first && ids[i + 1] == second) {
        uint32_t left, right;
        if (!out.empty()) {
          left = out.back();
          deltas.emplace_back(Deltas{Pair{left, first}, -1});
          deltas.emplace_back(Deltas{Pair{left, new_id}, 1});
        }
        deltas.emplace_back(Deltas{Pair{first, second}, -1});
        if (i + 2 < n) {
          right = ids[i + 2];
          deltas.emplace_back(Deltas{Pair{second, right}, -1});
          deltas.emplace_back(Deltas{Pair{new_id, right}, 1});
        }
        out.push_back(new_id);
        i += 2;
      } else {
        out.push_back(ids[i]);
        i += 1;
      }
    }
    ids = std::move(out);
    return deltas;
  }
};
struct WordCounts {
  // std::vector<std::vector<uint32_t>> words;
  std::vector<Word> words;
  std::vector<uint32_t> counts;
};
