#pragma once

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <unordered_map>

#include "core.h"
// #include "pair_counts.h"
// #include "thread_pool.h"
// #include "word_counts.h"

using Vocab = std::unordered_map<Pair, uint32_t, PairHash>;
class Tokenizer {
private:
  const char *pattern_str;
  pcre2_code *complied_pattern;

  struct MergeEntry {
    uint32_t first;
    uint32_t second;
    uint32_t id;
  };

public:
  Vocab merges;

  Tokenizer(const char *pattern_str = GPT4_PATTERN);
  ~Tokenizer();

  void train_vocab(const char *FILENAME, uint32_t vocab_size,
                   size_t buffer_size = BUFFER_LINES);
  bool save_vocab(const char *FILENAME);
  bool load_vocab(const char *FILENAME);
  std::vector<uint32_t> encode(const char *text);
  std::string decode(const std::vector<uint32_t> &ids);
};
