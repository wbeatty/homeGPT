#pragma once

#include <cstddef>
#include <sys/mman.h>
#include <vector>

constexpr size_t INPUT_SIZE = 768;
constexpr size_t HIDDEN_SIZE = 4 * INPUT_SIZE;    // 3072
constexpr size_t MAX_TOKENS = 1024;
constexpr size_t VOCAB_SIZE = 50257;
constexpr size_t NUM_HEADS = 12;
constexpr size_t HEAD_SIZE = INPUT_SIZE / NUM_HEADS;    // 64

struct Tensor {
    float* data;
    std::vector<size_t> shape;
};

struct Block {
    Tensor ln_1_weight, ln_1_bias;
    Tensor c_attn_weight, c_attn_bias;
    Tensor attn_proj_weight, attn_proj_bias;
    Tensor ln_2_weight, ln_2_bias;
    Tensor mlp_fc_weight, mlp_fc_bias;
    Tensor mlp_proj_weight, mlp_proj_bias;
};

struct State {
    size_t T = 0;                // tokens so far
    // [1024, 768]   main data, updated in place. allocated once at full size
    std::vector<float> x = std::vector<float>(MAX_TOKENS * INPUT_SIZE);
    // [1024, 2304]  c_attn output, each row is query | key | value
    std::vector<float> qkv = std::vector<float>(MAX_TOKENS * 3 * INPUT_SIZE);
    // [1024, 768]   attention result, before c_proj
    std::vector<float> attn_out = std::vector<float>(MAX_TOKENS * INPUT_SIZE);
    // [1024, 3072]  MLP middle layer
    std::vector<float> hidden = std::vector<float>(MAX_TOKENS * HIDDEN_SIZE);
    // [1024, 768]   layernorm / projection output
    std::vector<float> tmp = std::vector<float>(MAX_TOKENS * INPUT_SIZE);
    // [50257]       score of each vocab token being next
    std::vector<float> logits = std::vector<float>(VOCAB_SIZE);
};

struct Model {
    void* map = nullptr;
    size_t size;

    Tensor wte, wpe;
    std::vector<Block> blocks;
    Tensor ln_f_weight, ln_f_bias;

    Model() = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    ~Model() = default;

    // Run the whole model on tokens. Afterwards st.logits scores the next token.
    void forward(const std::vector<size_t>& tokens, State& st) const;

    // Fill st.x with one row per token (token embedding + position embedding)
    // and set st.T. The blocks overwrite x, so pass the full token list each time.
    void embed(const std::vector<size_t>& tokens, State& st) const;

    // First half of a block: x = x + attention(layernorm(x))
    static void attention(const Block& block, State& st);

    // Second half of a block: x = x + mlp(layernorm(x))
    static void mlp(const Block& block, State& st);

    // Final layernorm on x, then score every vocab token using the last row of x
    void compute_logits(State& st) const;

    // Normalize each row of in to mean 0 and variance 1, then apply the learned
    // weight (scale) and bias (shift). in and out are [T, 768] and may be the same.
    static void layernorm(const Tensor& in, const Tensor& weight, const Tensor& bias, Tensor& out);

    // Turn n scores into probabilities that sum to 1, in place
    static void softmax(float* row, size_t n);

    // GELU activation (the tanh approximation, which GPT-2 was trained with), in place
    static void gelu(float* data, size_t n);

    // Add bias to every row of t, in place
    static void add_bias(Tensor& t, const Tensor& bias);

    // out = a * b, for 2D tensors: [n, m] * [m, p] -> [n, p]
    // The caller allocates out, and it must not share memory with a or b.
    static void matmul(const Tensor& a, const Tensor& b, Tensor& out);
};
