#include "pair_counts.h"
#include <thread>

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
