#include "tokenizer.h"

int main() {
  Tokenizer tok;
  tok.train_vocab("corpus.txt", 300);
  auto ids = tok.encode("Vo Tuan kiet dep trai vai ca loz\n");
  auto decoded_text = tok.decode(ids);
  std::cout << "Decoded text : " << decoded_text;
}
