// dump <model> <ids comma> <out.bin> <chunk> [top_k]: f32 logits of every position, row after row.
// The prompt goes in llama_decode calls of <chunk> tokens: the whole prompt (prefill path), 1 (decode path) or
// anything between. top_k overrides nemochonk.attention.indexer.top_k. CPU only, 12 threads, no weight repacking
// (the repacked copy of 53 GB would not fit in 48 GB of RAM; the weights stay mmapped).
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sstream>
int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "dump <model> <ids> <out.bin> <chunk> [top_k]\n"); return 2; }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    std::vector<llama_model_kv_override> ov;
    if (argc > 5) {
        llama_model_kv_override o{};
        o.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        strcpy(o.key, "nemochonk.attention.indexer.top_k");
        o.val_i64 = atoll(argv[5]);
        ov.push_back(o);
        ov.push_back(llama_model_kv_override{});
        mp.kv_overrides = ov.data();
    }
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 1;
    std::vector<llama_token> toks; std::stringstream ss(argv[2]); std::string s;
    while (std::getline(ss, s, ',')) toks.push_back(std::atoi(s.c_str()));
    int chunk = std::atoi(argv[4]);
    auto cp = llama_context_default_params();
    cp.n_ctx = toks.size() + 16; cp.n_batch = chunk; cp.n_ubatch = chunk; cp.n_threads = 12; cp.n_threads_batch = 12;
    llama_context * c = llama_init_from_model(m, cp);
    int nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    FILE * f = fopen(argv[3], "wb");
    llama_batch b = llama_batch_init(chunk, 0, 1);
    for (size_t i0 = 0; i0 < toks.size(); i0 += chunk) {
        int n = (int) std::min<size_t>(chunk, toks.size() - i0);
        for (int j = 0; j < n; j++) {
            b.token[j] = toks[i0 + j]; b.pos[j] = i0 + j; b.n_seq_id[j] = 1; b.seq_id[j][0] = 0; b.logits[j] = 1;
        }
        b.n_tokens = n;
        if (llama_decode(c, b)) { fprintf(stderr, "decode failed\n"); return 1; }
        for (int j = 0; j < n; j++) fwrite(llama_get_logits_ith(c, j), 4, nv, f);
        fflush(f);
        fprintf(stderr, "%zu/%zu\n", i0 + n, toks.size());
    }
    fclose(f);
    fprintf(stderr, "wrote %zu x %d\n", toks.size(), nv);
}
