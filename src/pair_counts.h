#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <queue>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "general.h"

using PairCounts = std::unordered_map<Pair, uint32_t, PairHash>;
using Vocab = std::unordered_map<Pair, uint32_t, PairHash>;
using Wtu = std::unordered_map<Pair, std::unordered_set<uint32_t>, PairHash>;

struct MergeJob {
  Pair pair;
  uint64_t count;
  std::unordered_set<uint32_t> pos;
  // bool operator<(const MergeJob &other) {
  //   return pair == other.pair && count == other.count;
  // }
  bool operator<(const MergeJob &other) const {
    if (this->count != other.count) {
      return this->count < other.count; // Max-heap on count
    }
    // Ties broken by ascending pair values (Min-heap behavior using operator>)
    return this->pair > other.pair;
  }
};

void count_pairs_worker(const WordCounts &wc, size_t start_idx, size_t end_idx,
                        PairCounts &local_pc, Wtu &local_wtu);
void count_pairs_parallel(const WordCounts &wc, size_t num_threads,
                          PairCounts &global_pc, Wtu &global_wtu);

// --- Deserialization ---
bool deserialize_word_counts_binary(const std::string &filename,
                                    WordCounts &wc);

void train_vocab(WordCounts wc, uint32_t vocab_size);
