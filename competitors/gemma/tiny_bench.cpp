// Use the benchmark's HF tokenizer and stop IDs with tiny-gemma's greedy kernels.
#include <iostream>
#include <unordered_map>
#include "transformer.hpp"

int main(int argc, char **argv) {
    if (argc < 5) return 1;
    auto cfg = gemma::CONFIG_MAP.at(argv[2]);
    int limit = std::stoi(argv[3]);
    std::vector<int> stop, ids;
    for (int i = 4; i < argc; ++i) stop.push_back(std::stoi(argv[i]));
    for (int id; std::cin >> id;) {
        if (id < 0 || id >= cfg.n_vocab) return 1;
        ids.push_back(id);
    }
    if (ids.empty() || limit < 1 || ids.size() + limit > cfg.n_pos) return 1;

    gemma::Transformer model(cfg);
    gemma::read_weights(&model, argv[1]);
    auto start = std::chrono::steady_clock::now();
    decode::RoPE rope(&model.cfg, false), local(&model.cfg, true);
    lut::GeLUTable table{-4.0, 4.0, 1024};
    decode::DecodeState state(1, &model.cfg);
    tensor::tokens prompt(1, ids.size()), token(1, 1);
    std::copy(ids.begin(), ids.end(), prompt.data.get());
    tensor::activation logits(1, 1, cfg.n_vocab);
    gemma::forward_prefill(&logits, &prompt, &model, &state, &rope, &local, &table);
    for (int i = 0; i < limit; ++i) {
        if (i) gemma::forward_decode(&logits, &token, &model, &state, &rope, &local,
                                     ids.size() + i - 1, &table);
        ops::argmax_logits(&token, &logits);
        int id = token.data[0];
        std::cout << id << ' ';
        if (std::find(stop.begin(), stop.end(), id) != stop.end()) break;
    }
    std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    std::cout << elapsed.count() << '\n';
}
