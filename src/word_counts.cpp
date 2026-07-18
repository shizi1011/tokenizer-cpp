#include "word_counts.h"
#include "general.h"
#include "thread_pool.h"
// --- Serialization ---
bool serialize_word_counts_binary(const std::string &filename,
                                  const WordCounts &wc) {
  // Open file in binary mode
  std::ofstream out(filename, std::ios::binary);
  if (!out) {
    std::cerr << "Failed to open file for binary writing: " << filename << "\n";
    return false;
  }

  // 1. Write the total number of words
  size_t num_words = wc.counts.size();
  out.write(reinterpret_cast<const char *>(&num_words), sizeof(num_words));

  // 2. Write the entire counts vector in one massive contiguous chunk
  out.write(reinterpret_cast<const char *>(wc.counts.data()),
            num_words * sizeof(uint32_t));

  // 3. Write the words array
  for (size_t i = 0; i < num_words; ++i) {
    // Write the length of the current word
    size_t word_len = wc.words[i].ids.size();
    out.write(reinterpret_cast<const char *>(&word_len), sizeof(word_len));

    // Write the characters (uint32_t) of the word in one chunk
    out.write(reinterpret_cast<const char *>(wc.words[i].ids.data()),
              word_len * sizeof(uint32_t));
  }

  return out.good();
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

// --- Core Logic ---

void word_count_worker(const std::vector<std::string> &lines, size_t start,
                       size_t end, pcre2_code *re, WordMap &local_map) {

  pcre2_match_data *match_data =
      pcre2_match_data_create_from_pattern(re, nullptr);
  PCRE2_SIZE *ovector = pcre2_get_ovector_pointer(match_data);

  for (size_t i = start; i < end; ++i) {
    const std::string &line = lines[i];
    PCRE2_SIZE offset = 0;

    while (pcre2_jit_match(re, (PCRE2_SPTR)line.c_str(), line.length(), offset,
                           PCRE2_NO_UTF_CHECK, match_data, nullptr) >= 0) {

      size_t len = ovector[1] - ovector[0];
      std::string_view match_view(line.data() + ovector[0], len);

      // Performance: lookup using string_view.
      // Only allocate std::string if it's a new word.
      auto it = local_map.find(match_view);
      if (it != local_map.end()) {
        it->second++;
      } else {
        local_map.emplace(std::string(match_view), 1);
      }

      offset = ovector[1];
    }
  }
  pcre2_match_data_free(match_data);
}

void save_word_counts(const std::string &filename, const WordCounts &wc) {
  std::ofstream fp(filename);
  if (!fp) {
    std::cerr << "Failed to open file for writing: " << filename << "\n";
    return;
  }

  for (size_t i = 0; i < wc.words.size(); i++) {
    for (uint32_t char_val : wc.words[i].ids) {
      unsigned char c = static_cast<unsigned char>(char_val);
      switch (c) {
      case '\n':
        fp << "\\n";
        break;
      case '\r':
        fp << "\\r";
        break;
      case '\t':
        fp << "\\t";
        break;
      case '\\':
        fp << "\\\\";
        break;
      default:
        fp << c;
        break;
      }
    }
    fp << "\t" << wc.counts[i] << "\n";
  }
}

WordCounts word_count_stream_buffer(std::ifstream &fp) {
  int errornumber;
  PCRE2_SIZE erroroffset;

  // 1. Compile Regex Pattern
  pcre2_code *re =
      pcre2_compile((PCRE2_SPTR)GPT4_PATTERN, PCRE2_ZERO_TERMINATED, PCRE2_UTF,
                    &errornumber, &erroroffset, nullptr);

  if (re == nullptr) {
    PCRE2_UCHAR buffer[256];
    pcre2_get_error_message(errornumber, buffer, sizeof(buffer));
    std::cerr << "PCRE2 compilation failed at offset " << erroroffset << ": "
              << buffer << "\n";
    return {};
  }
  pcre2_jit_compile(re, PCRE2_JIT_COMPLETE);

  WordMap global_counts;

  std::string line;
  std::vector<std::string> buffer;
  buffer.reserve(BUFFER_LINES);

  // Lambda to process a chunk of lines concurrently
  // auto process_batch = [&]() {
  //   size_t n_lines = buffer.size();
  //   if (n_lines == 0)
  //     return;
  //
  //   size_t num_threads = std::min(MAX_NUM_THREADS, n_lines);
  //   std::vector<std::thread> threads;
  //   std::vector<WordMap> local_maps(num_threads);
  //
  //   size_t lines_per_thread = n_lines / num_threads;
  //
  //   // Dispatch threads
  //   for (size_t i = 0; i < num_threads; ++i) {
  //     size_t start = i * lines_per_thread;
  //     size_t end =
  //         (i == num_threads - 1) ? n_lines : (i + 1) * lines_per_thread;
  //     threads.emplace_back(word_count_worker, std::cref(buffer), start, end,
  //     re,
  //                          std::ref(local_maps[i]));
  //   }
  //
  //   // Join threads and merge maps
  //   for (size_t i = 0; i < num_threads; ++i) {
  //     threads[i].join();
  //     for (const auto &[word, count] : local_maps[i]) {
  //       global_counts[word] += count;
  //     }
  //   }
  //
  //   std::cout << "Processed " << n_lines << " lines\n";
  //   buffer.clear();
  // };
  //
  // // 2. Read file in batches
  // while (std::getline(fp, line)) {
  //   buffer.push_back(std::move(line));
  //   if (buffer.size() == BUFFER_LINES) {
  //     process_batch();
  //   }
  // }
  // process_batch(); // Flush remaining lines
  //
  ThreadPool pool{MAX_NUM_THREADS};
  auto process_batch = [&]() {
    if (buffer.empty())
      return;

    size_t n_lines = buffer.size();

    size_t num_threads = std::min(MAX_NUM_THREADS, n_lines);

    std::vector<WordMap> local_maps(num_threads);

    std::vector<std::future<void>> futures;

    size_t lines_per_thread = n_lines / num_threads;

    for (size_t i = 0; i < num_threads; ++i) {

      size_t start = i * lines_per_thread;

      size_t end =
          (i == num_threads - 1) ? n_lines : (i + 1) * lines_per_thread;

      futures.emplace_back(

          pool.enqueue([&, i, start, end] {
            word_count_worker(buffer, start, end, re, local_maps[i]);
          })

      );
    }

    for (auto &f : futures)
      f.get();

    for (auto &local : local_maps)
      for (auto &[word, count] : local)
        global_counts[word] += count;

    buffer.clear();
  };
  // 2. Read file in batches
  while (std::getline(fp, line)) {
    buffer.push_back(std::move(line));
    if (buffer.size() == BUFFER_LINES) {
      process_batch();
    }
  }
  process_batch(); // Flush remaining lines

  // 3. Materialize words and counts
  WordCounts wc;
  wc.words.reserve(global_counts.size());
  wc.counts.reserve(global_counts.size());

  for (const auto &[word, count] : global_counts) {
    std::vector<uint32_t> ids;
    ids.reserve(word.length());
    for (char c : word) {
      ids.push_back(static_cast<uint32_t>(static_cast<unsigned char>(c)));
    }
    wc.words.push_back(Word{std::move(ids)});
    wc.counts.push_back(count);
  }

  pcre2_code_free(re);
  return wc;
}

int main(int argc, char *argv[]) {
  if (argc != 2) {
    std::cerr << "Usage: " << argv[0] << " <directory>\n";
    return 1;
  }

  std::ifstream fp(argv[1]);
  if (!fp) {
    std::cerr << "Failed to open file: " << argv[1] << "\n";
    return 1;
  }

  auto start = std::chrono::steady_clock::now();

  WordCounts wc = word_count_stream_buffer(fp);

  auto end = std::chrono::steady_clock::now();
  std::chrono::duration<double> time_taken = end - start;

  std::cout << "Elapsed wall-clock time for word_count: " << time_taken.count()
            << " seconds\n";
  serialize_word_counts_binary("word_counts.bin", wc);
  save_word_counts("word_counts.txt", wc);
  return EXIT_SUCCESS;
}
