#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <sys/mman.h>
#include <vector>

constexpr size_t INPUT_SIZE = 768;
constexpr size_t HIDDEN_SIZE = 4 * INPUT_SIZE;    // 3072
constexpr size_t MAX_TOKENS = 1024;
constexpr size_t VOCAB_SIZE = 50257;
constexpr size_t NUM_LAYERS = 12;
constexpr size_t NUM_HEADS = 12;
constexpr size_t HEAD_SIZE = INPUT_SIZE / NUM_HEADS;    // 64

struct Tensor {
    float* data;
    std::vector<size_t> shape;
};

// 16-bit float: half the memory of a float, with about 3 digits of precision
using half = _Float16;

// A weight matrix for matmul, stored transposed as [outputs, inputs] in 16 bits.
// matmul spends most of its time waiting for weights to arrive from memory, so making
// them half the size makes it almost twice as fast.
struct WeightMatrix {
    std::vector<half> data;
    std::vector<size_t> shape;
};

struct Block {
    Tensor ln_1_weight, ln_1_bias;
    WeightMatrix c_attn_weight, attn_proj_weight;
    Tensor c_attn_bias, attn_proj_bias;
    Tensor ln_2_weight, ln_2_bias;
    WeightMatrix mlp_fc_weight, mlp_proj_weight;
    Tensor mlp_fc_bias, mlp_proj_bias;
};

// The parts of a pass that get timed. Anything else (embedding, layernorm, adding
// biases and residuals) is logged as "other".
enum Stage { ATTN_MATMUL, ATTN_HEADS, MLP_MATMUL, GELU, LOGITS, NUM_STAGES };
constexpr const char* STAGE_NAMES[NUM_STAGES] = {"attention matmul", "attention heads", "mlp matmul", "gelu", "logits"};

struct State {
    // time spent in each stage during the last forward(), summed over the layers
    std::array<double, NUM_STAGES> stage_ms{};

    size_t T = 0;                // tokens in this pass, the rows of x in use
    size_t cached = 0;           // tokens from earlier passes, already in the KV cache

    // [12, 1024, 768]  KV cache: every token's key and value, for each layer
    std::vector<float> k_cache = std::vector<float>(NUM_LAYERS * MAX_TOKENS * INPUT_SIZE);
    std::vector<float> v_cache = std::vector<float>(NUM_LAYERS * MAX_TOKENS * INPUT_SIZE);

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

// Adds the time from its creation to the end of its scope to a stage.
class StageTimer {
private:
    using Clock = std::chrono::steady_clock;
    double& total;
    Clock::time_point start = Clock::now();

public:
    StageTimer(State& st, Stage stage) : total(st.stage_ms[stage]) {}
    ~StageTimer() { total += std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }
};

struct Model {
    void* map = nullptr;
    size_t size;

    Tensor wte, wpe;
    WeightMatrix output_weight;    // wte again in 16 bits, for the logits
    std::vector<Block> blocks;
    Tensor ln_f_weight, ln_f_bias;

    Model() = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    ~Model() = default;

    // Run the model on new_tokens, which continue the text already in st's cache.
    // Pass the whole prompt first, then only each new token. Use a new State for a
    // new text. Afterwards st.logits scores the next token.
    void forward(const std::vector<size_t>& new_tokens, State& st) const;

    // Fill st.x with one row per new token (token embedding + position embedding)
    // and set st.T. Positions carry on from the tokens already cached.
    void embed(const std::vector<size_t>& new_tokens, State& st) const;

    // First half of a block: x = x + attention(layernorm(x))
    // Adds the new keys and values to the cache, so it needs to know which layer it is.
    static void attention(const Block& block, size_t layer, State& st);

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

    // out = a * b, where b is passed transposed: a is [n, m], b_t is [p, m], out is [n, p].
    // Each output is then the dot product of a row of a and a row of b_t. The outputs
    // are split over all the threads.
    // The caller allocates out, and it must not share memory with a or b_t.
    static void matmul(const Tensor& a, const WeightMatrix& b_t, Tensor& out);
};
