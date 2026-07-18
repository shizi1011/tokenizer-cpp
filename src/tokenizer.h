#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <queue>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "general.h"
#include "pair_counts.h"
#include "thread_pool.h"
#include "word_counts.h"

using Vocab = std::unordered_map<Pair, uint32_t, PairHash>;
class Tokenizer {
private:
  const char *pattern_str;
  pcre2_code *complied_pattern;
  void word_count_worker(const std::vector<std::string> &lines, size_t start,
                         size_t end, WordMap &local_map);
  WordCounts word_count_stream_buffer(std::ifstream &fp);

public:
  Vocab merges;
  Tokenizer(const char *pattern_str = GPT4_PATTERN);
  ~Tokenizer();
  void train_vocab(const char *text, uint32_t vocab_size,
                   size_t buffer_size = 8192, const char *pattern = nullptr);
  std::vector<uint32_t> encode(const char *text);
  std::string decode(const std::vector<uint32_t> &ids);
};
