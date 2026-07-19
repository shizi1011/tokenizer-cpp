#include "tokenizer.h"
#include <iostream>
// #include <cstdio>

int main() {
  Tokenizer tok;
  tok.train_vocab("../data/corpus.txt", 300);
  const char *text{"Time is the cruelest cut."};
  std::cout << "Text : " << text << "\n";
  auto ids = tok.encode(text);
  std::cout << "Encoded ids : ";
  for (auto &id : ids) {
    std::cout << id << " ";
  }

  auto decoded_text = tok.decode(ids);
  std::cout << "\nDecoded text : " << decoded_text;
}
