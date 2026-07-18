// #include <algorithm>
// #include <cstdint>
// #include <fstream>
// #include <iostream>
// #include <queue>
// #include <thread>
// #include <unordered_map>
// #include <unordered_set>
// #include <vector>

// #include "general.h"
#include "pair_counts.h"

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
// struct PairHash {
//   size_t operator()(const Pair &p) const {
//     return (static_cast<uint64_t>(p.first) << 32) | p.second;
//   }
// };
// struct PairHash {
//     size_t operator()(const Pair& p) const noexcept {
//         size_t h1 = std::hash<uint32_t>{}(p.first);
//         size_t h2 = std::hash<uint32_t>{}(p.second);

//         // boost::hash_combine
//         return h1 ^ (h2 + 0x9e3779b9u + (h1 << 6) + (h1 >> 2));
//     }
// };

// struct MergeJob {
//   Pair pair;
//   uint64_t count;
//   std::unordered_set<uint32_t> pos;
//   // bool operator<(const MergeJob &other) {
//   //   return pair == other.pair && count == other.count;
//   // }
//   bool operator<(const MergeJob &other) const {
//     if (this->count != other.count) {
//       return this->count < other.count; // Max-heap on count
//     }
//     // Ties broken by ascending pair values (Min-heap behavior using
//     operator>) return this->pair > other.pair;
//   }
// };
// struct CompareMergeJob {
//   bool operator()(const MergeJob &j1, const MergeJob &j2) const {
//     if (j1.count != j2.count) {
//       return j1.count > j2.count;
//     }
//   }
// };

// using PairCounts = std::unordered_map<Pair, uint32_t, PairHash>;
// using Vocab = std::unordered_map<Pair, uint32_t, PairHash>;
// using Wtu = std::unordered_map<Pair, std::unordered_set<uint32_t>, PairHash>;

void count_pairs_worker(const WordCounts &wc, size_t start_idx, size_t end_idx,
                        PairCounts &local_pc, Wtu &local_wtu) {
  for (size_t i = start_idx; i < end_idx; ++i) {
    Word w = wc.words[i];
    // std::vector<uint32_t> w = wc.words[i];
    uint32_t count = wc.counts[i];
    if (w.ids.size() > 1 && count != 0) {
      for (size_t j = 0; j < w.ids.size() - 1; ++j) {
        int absent;
        Pair p{w.ids[j], w.ids[j + 1]};

        // 1. Update local_pc
        local_pc[p] += count;

        // 2 . Update local_wtu
        local_wtu[p].emplace((uint32_t)i);
      }
    }
  }
}

void count_pairs_parallel(const WordCounts &wc, size_t num_threads,
                          PairCounts &global_pc, Wtu &global_wtu) {
  int n_threads = std::min(num_threads, MAX_NUM_THREADS);
  std::vector<std::thread> threads;
  std::vector<PairCounts> local_pcs(n_threads);
  std::vector<Wtu> local_wtus(n_threads);
  size_t n_words = wc.words.size();
  size_t chunk_size = n_words / n_threads;
  for (size_t i = 0; i < n_threads; ++i) {
    size_t start_idx = i * chunk_size;
    size_t end_idx = (i == n_threads - 1) ? n_words : (i + 1) * chunk_size;
    threads.emplace_back(count_pairs_worker, wc, start_idx, end_idx,
                         std::ref(local_pcs[i]), std::ref(local_wtus[i]));
  }
  //   PairCounts global_pc;
  //   Wtu global_wtu;
  for (size_t i = 0; i < n_threads; ++i) {
    threads[i].join();
    for (const auto &[p, c] : local_pcs[i]) {
      global_pc[p] += c;
    }
    for (auto &[p, iset] : local_wtus[i]) {
      global_wtu[p].merge(iset);
    }
  }
}

// --- Deserialization ---
bool deserialize_word_counts_binary(const std::string &filename,
                                    WordCounts &wc) {
  // Open file in binary mode
  std::ifstream in(filename, std::ios::binary);
  if (!in) {
    std::cerr << "Failed to open file for binary reading: " << filename << "\n";
    return false;
  }

  // 1. Read the total number of words
  size_t num_words = 0;
  in.read(reinterpret_cast<char *>(&num_words), sizeof(num_words));

  // 2. Pre-allocate and read the entire counts vector in one chunk
  wc.counts.resize(num_words);
  in.read(reinterpret_cast<char *>(wc.counts.data()),
          num_words * sizeof(uint32_t));

  // 3. Pre-allocate and read the words array
  wc.words.resize(num_words);
  for (size_t i = 0; i < num_words; ++i) {
    size_t word_len = 0;
    in.read(reinterpret_cast<char *>(&word_len), sizeof(word_len));

    wc.words[i].ids.resize(word_len);
    in.read(reinterpret_cast<char *>(wc.words[i].ids.data()),
            word_len * sizeof(uint32_t));
  }

  return in.good();
}

void train_vocab(WordCounts wc, uint32_t vocab_size) {
  uint32_t num_merges = vocab_size - 256;
  Vocab merges;
  PairCounts pc;
  Wtu wtu;

  // ---- Load count pairs ----
  std::cout << "Pair counts parallel...\n";
  auto start = std::chrono::steady_clock::now();
  count_pairs_parallel(wc, 4, pc, wtu);
  auto end = std::chrono::steady_clock::now();
  std::chrono::duration<double> time_taken = end - start;
  std::cout << "Elapsed wall-clock time for pair count: " << time_taken.count()
            << " seconds\n";
  // count_pairs_parallel(wc, 4, pc, wtu);

  // ---- Build heap ----
  std::priority_queue<MergeJob> heap;
  for (auto &[p, pos] : wtu) {
    uint32_t c = pc[p];
    if (c > 0) {
      heap.push(MergeJob{p, (uint64_t)c, pos});
    }
  }

  // ---- Merge loop ----
  uint32_t merges_done = 0;
  uint32_t last_log_percent = 0;
  while (merges_done < num_merges) {
    if (heap.empty())
      break;
    auto top = heap.top();
    heap.pop();

    // Lazy refresh: if the count changed since we queued this job, update and
    // requeue
    auto current = pc[top.pair];
    if (current <= 0)
      // Pair no longer exists or has non-positive count, skip it
      continue;
    if (top.count != current) {
      // std::printf("top : %ld, current : %d\n", top.count, current);
      top.count = current;
      heap.push(top);
      continue;
    }

    // Record merge
    uint32_t new_id = 256 + merges_done;
    merges[top.pair] = new_id;

    Wtu local_pos_updates;
    for (auto &word_idx : top.pos) {
      std::vector<Deltas> changes =
          wc.words[word_idx].merge_pair(top.pair, new_id);
      for (auto &[pair, delta] : changes) {
        uint32_t delta_total = delta * wc.counts[word_idx];
        if (delta_total != 0) {
          pc[pair] += delta_total;
          if (delta > 0) {
            local_pos_updates[pair].insert(word_idx);
          }
        }
      }
    }

    for (auto &[pair, pos] : local_pos_updates) {
      uint32_t count = pc[pair];
      if (count > 0) {
        heap.push(MergeJob{pair, count, pos});
      }
    }

    ++merges_done;
    float current_percent = (merges_done * 100) / (float)num_merges;
    if (current_percent > last_log_percent) {
      std::printf("Progress: {%f} ({%d}/{%d} merges) - Last merge: {%d,%d} -> "
                  "{%d} (frequency: {%ld})\n",
                  current_percent, merges_done, num_merges, top.pair.first,
                  top.pair.second, new_id, top.count);
      last_log_percent = current_percent;
    }
  }
}

// int main() {
//   // Word count
//   WordCounts wc;
//   std::cout << "Loading word counts...\n";
//   auto start = std::chrono::steady_clock::now();
//   deserialize_word_counts_binary("word_counts.bin", wc);
//   auto end = std::chrono::steady_clock::now();
//   std::chrono::duration<double> time_taken = end - start;
//   std::cout << "Word counts loaded\n";
//   std::cout << "Elapsed wall-clock time for loading word_count: "
//             << time_taken.count() << " seconds\n";
//
//   train_vocab(wc, 300);
//
//   // Pair count
//   // PairCounts global_pc;
//   // Wtu global_wtu;
//   // start = std::chrono::steady_clock::now();
//   // count_pairs_parallel(wc, 4, global_pc, global_wtu);
//   // end = std::chrono::steady_clock::now();
//   // time_taken = end - start;
//   // std::cout << "Elapsed wall-clock time for pair_count: " <<
//   // time_taken.count()
//   //           << " seconds\n";
//   // int i = 0;
//   // for (auto const &[p, c] : global_pc) {
//   //   if (i > 100)
//   //     break;
//   //   std::printf("pc : (%d,%d),count : %d, word idx : ", p.first, p.second,
//   //   c);
//   //   // std::printf("pc : (%d,%d) : ", p.first, p.second);
//   //   std::cout << "{";
//   //   for (const uint32_t &num : global_wtu[p]) {
//   //     std::cout << num << ", ";
//   //   }
//   //   std::cout << "}\n";
//   //   ++i;
//   // }
// }
