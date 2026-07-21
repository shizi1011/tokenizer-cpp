#include "core.h"

#include "tokenizer.h"

#include "pair_counts.h"
#include "word_counts.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>

Tokenizer::Tokenizer(const char *pattern) : pattern_str(pattern) {

  int errornumber;
  PCRE2_SIZE erroroffset;

  // 1. Compile Regex Pattern
  complied_pattern =
      pcre2_compile((PCRE2_SPTR)pattern_str, PCRE2_ZERO_TERMINATED, PCRE2_UTF,
                    &errornumber, &erroroffset, nullptr);

  if (!complied_pattern) {
    PCRE2_UCHAR buffer[256];
    pcre2_get_error_message(errornumber, buffer, sizeof(buffer));
    std::cerr << "PCRE2 compilation failed at offset " << erroroffset << ": "
              << buffer << "\n";
    // return {};
  }
  pcre2_jit_compile(complied_pattern, PCRE2_JIT_COMPLETE);

  // #ifdef PCRE2_JIT
  //   pcre2_jit_compile(complied_pattern, PCRE2_JIT_COMPLETE);
  // #endif
}

Tokenizer::~Tokenizer() { pcre2_code_free(complied_pattern); }

void Tokenizer::train_vocab(const char *FILENAME, uint32_t vocab_size,
                            size_t buffer_size) {

  uint32_t num_merges = vocab_size - 256;
  merges.clear();

  // ---- Words Count ----
  std::ifstream fp(FILENAME);
  if (!fp) {
    std::cerr << "Failed to open file: " << FILENAME << "\n";
    return;
  }
  std::cout << "Count word parallel !\n";
  WordCounts wc = word_count_stream_buffer(fp, complied_pattern);
  std::cout << "Done count word parallel !\n";

  // ---- Pairs Count ----
  //   std::cout << "Pair counts parallel...\n";
  PairCounts pc; // pair counts
  Wtu wtu;       // where to update

  std::cout << "Count pair parallel !\n";
  count_pairs_parallel(wc, 4, pc, wtu);
  std::cout << "Done count pair parallel !\n";

  // ---- Build heap ----
  std::cout << "Buid heap !\n";
  std::priority_queue<MergeJob> heap;
  for (auto &[p, pos] : wtu) {
    uint32_t c = pc[p];
    if (c > 0) {
      heap.push(MergeJob{p, (uint64_t)c, pos});
    }
  }
  std::cout << "Done Buid heap !\n";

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

    // Record vocab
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

bool Tokenizer::save_vocab(const char *FILENAME) {

  // Open file in binary mode
  std::ofstream out(FILENAME, std::ios::binary);
  if (!out) {
    std::cerr << "Failed to open file for binary writing: " << FILENAME << "\n";
    return false;
  }

  // 1. Write the total number of vocab
  size_t num_merges = merges.size();
  out.write(reinterpret_cast<const char *>(&num_merges), sizeof(num_merges));

  // 2. Write the vocabs
  std::vector<MergeEntry> entries;

  entries.reserve(num_merges);
  for (const auto &[key, value] : merges) {
    entries.emplace_back(key.first, key.second, value);
  }

  out.write(reinterpret_cast<const char *>(entries.data()),
            num_merges * sizeof(MergeEntry));
  // for (const auto &[key, value] : merges) {
  //   out.write(reinterpret_cast<const char *>(&key.first), sizeof(uint32_t));
  //   out.write(reinterpret_cast<const char *>(&key.second), sizeof(uint32_t));
  //   out.write(reinterpret_cast<const char *>(&value), sizeof(uint32_t));
  // }
  return out.good();
}

bool Tokenizer::load_vocab(const char *FILENAME) {

  // Open file in binary mode
  std::ifstream in(FILENAME, std::ios::binary);

  if (!in) {
    std::cerr << "Failed to open file for binary reading: " << FILENAME << "\n";
    return false;
  }

  // 1. Read the total number of vocab
  size_t num_merges = 0;
  in.read(reinterpret_cast<char *>(&num_merges), sizeof(num_merges));

  // 2. Pre-allocate and read the vocab
  std::vector<MergeEntry> entries;

  entries.resize(num_merges);
  in.read(reinterpret_cast<char *>(entries.data()),
          num_merges * sizeof(MergeEntry));

  merges.clear();
  merges.reserve(num_merges);

  for (const auto &entry : entries) {
    merges.emplace(Pair{entry.first, entry.second}, entry.id);
  }
  // merges.clear();
  // merges.reserve(num_merges);
  // for (size_t i = 0; i < num_merges; ++i) {
  //   Pair p;
  //   in.read(reinterpret_cast<char *>(&p.first), sizeof(uint32_t));
  //   in.read(reinterpret_cast<char *>(&p.second), sizeof(uint32_t));
  //   uint32_t id;
  //   in.read(reinterpret_cast<char *>(&id), sizeof(uint32_t));
  //   merges.insert({p, id});
  // }
  return in.good();
}

std::vector<uint32_t> Tokenizer::encode(const char *text) {
  const size_t text_len = std::strlen(text);
  // std::string text_str{text};
  pcre2_match_data *match_data =
      pcre2_match_data_create_from_pattern(complied_pattern, nullptr);
  PCRE2_SIZE *ovector = pcre2_get_ovector_pointer(match_data);

  // const std::string text_str{text};
  PCRE2_SIZE offset = 0;
  std::vector<uint32_t> all_ids;
  while (pcre2_jit_match(complied_pattern, (PCRE2_SPTR)text, text_len, offset,
                         PCRE2_NO_UTF_CHECK, match_data, nullptr) >= 0) {

    PCRE2_SIZE start = ovector[0];
    PCRE2_SIZE end = ovector[1];
    size_t len = end - start;
    std::vector<uint32_t> ids;
    ids.reserve(ids.size() + len);
    for (size_t i = start; i < end; ++i) {
      // 3. Cast to unsigned char first to prevent negative byte
      // sign-extension
      ids.push_back(static_cast<uint32_t>(static_cast<unsigned char>(text[i])));
    }
    while (ids.size() >= 2) {
      bool found_best = false;
      size_t best_idx = 0;
      uint32_t best_new_id = std::numeric_limits<uint32_t>::max();

      for (size_t i = 0; i < ids.size() - 1; ++i) {
        Pair p{ids[i], ids[i + 1]};

        auto it = merges.find(p);
        if (it != merges.end()) {
          uint32_t new_id = it->second;

          if (!found_best || new_id < best_new_id) {
            found_best = true;
            best_idx = i;
            best_new_id = new_id;
          }
        };
      }
      if (found_best) {
        ids[best_idx] = best_new_id;
        ids.erase(ids.begin() + best_idx + 1);
      } else {
        // No more merges possible
        break;
      }
    }

    all_ids.insert(all_ids.end(), ids.begin(), ids.end());
    offset = ovector[1];
  }
  return all_ids;
}

std::string Tokenizer::decode(const std::vector<uint32_t> &ids) {

  // 1. Build initial reverse mapping: token_id -> bytes
  std::vector<std::vector<uint8_t>> vocab(256);
  for (uint32_t i = 0; i < 256; ++i) {
    vocab[i] = {static_cast<uint8_t>(i)};
  }

  // 2. Sort merges by token id to reconstruct bytes in order
  std::vector<std::pair<Pair, uint32_t>> sorted_merges(merges.begin(),
                                                       merges.end());
  std::sort(sorted_merges.begin(), sorted_merges.end(),
            [](const auto &a, const auto &b) { return a.second < b.second; });

  // 3. Reconstruct the full vocabulary
  for (const auto &merge : sorted_merges) {
    uint32_t left = merge.first.first;
    uint32_t right = merge.first.second;
    uint32_t merged_id = merge.second;

    // Bounds checking
    if (left >= vocab.size() || right >= vocab.size()) {
      throw std::invalid_argument("Invalid token id in merge");
    }

    // Clone the left bytes and extend with the right bytes
    std::vector<uint8_t> merged_bytes = vocab[left];
    merged_bytes.insert(merged_bytes.end(), vocab[right].begin(),
                        vocab[right].end());

    // Resize if necessary and assign
    if (vocab.size() <= merged_id) {
      vocab.resize(merged_id + 1);
    }
    vocab[merged_id] = std::move(merged_bytes);
  }

  // 4. Convert each token id to bytes and concatenate
  std::string result;
  for (uint32_t id : ids) {
    // Check if id exists in vocab (and ensure it's not an empty placeholder)
    if (id >= vocab.size() || (id > 255 && vocab[id].empty())) {
      throw std::invalid_argument("Unknown token id: " + std::to_string(id));
    }

    // Append bytes to string
    result.append(vocab[id].begin(), vocab[id].end());
  }

  // C++ std::string doesn't validate UTF-8 natively.
  // It will happily hold any sequence of bytes.
  return result;
}
