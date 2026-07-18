#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include "general.h"

static const char *GPT4_PATTERN =
    "'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|\\p{N}{1,3}| "
    "?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+";

// static const size_t MAX_NUM_THREADS = 4;
// static const size_t BUFFER_LINES = 8192;

// C++20 Heterogeneous lookup hash: allows unordered_map to use string_view for
// lookups without allocating a std::string on every check.
struct string_hash {
  using is_transparent = void;
  size_t operator()(std::string_view txt) const {
    return std::hash<std::string_view>{}(txt);
  }
  size_t operator()(const std::string &txt) const {
    return std::hash<std::string>{}(txt);
  }
};

using WordMap =
    std::unordered_map<std::string, int, string_hash, std::equal_to<>>;

// --- Serialization ---
bool serialize_word_counts_binary(const std::string &filename,
                                  const WordCounts &wc);
// --- Deserialization ---
bool deserialize_word_counts_binary(const std::string &filename,
                                    WordCounts &wc);

// --- Core Logic ---

void word_count_worker(const std::vector<std::string> &lines, size_t start,
                       size_t end, pcre2_code *re, WordMap &local_map);

void save_word_counts(const std::string &filename, const WordCounts &wc);
WordCounts word_count_stream_buffer(std::ifstream &fp);
