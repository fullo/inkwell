// dump1 <model> <ids comma> <out.bin>: like dump, but feeds one token per llama_decode (decode path)
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <sstream>
int main(int argc, char ** argv) {
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    std::vector<llama_token> toks; std::stringstream ss(argv[2]); std::string s;
    while (std::getline(ss, s, ',')) toks.push_back(std::atoi(s.c_str()));
    auto cp = llama_context_default_params();
    cp.n_ctx = toks.size() + 16; cp.n_threads = 4; cp.n_threads_batch = 4;
    llama_context * c = llama_init_from_model(m, cp);
    int nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    FILE * f = fopen(argv[3], "wb");
    llama_batch b = llama_batch_init(1, 0, 1);
    for (size_t i = 0; i < toks.size(); i++) {
        b.token[0] = toks[i]; b.pos[0] = i; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1; b.n_tokens = 1;
        if (llama_decode(c, b)) { fprintf(stderr, "decode failed\n"); return 1; }
        fwrite(llama_get_logits_ith(c, 0), 4, nv, f);
    }
    fclose(f);
}
