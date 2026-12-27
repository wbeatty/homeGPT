#include "model.hpp"
#include "threads.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numbers>
#include <stdexcept>

// The compiler can't reorder float additions, so with a single running sum it has to
// add one number at a time. Keeping 16 separate sums lets it use SIMD, which does
// several at once.
// b can be float or half. A half is converted to float as it's read, also with SIMD.
template <typename T>
static float dot(const float* a, const T* b, int n) {
    constexpr int LANES = 16;
    float sums[LANES] = {};

    int i = 0;
    for (; i + LANES <= n; i += LANES) {
        for (int lane = 0; lane < LANES; ++lane) {
            sums[lane] += a[i + lane] * static_cast<float>(b[i + lane]);
        }
    }

    float sum = 0.0f;
    for (int lane = 0; lane < LANES; ++lane) sum += sums[lane];

    // leftovers when n isn't a multiple of 16
    for (; i < n; ++i) sum += a[i] * static_cast<float>(b[i]);
    return sum;
}

void Model::forward(const std::vector<size_t>& new_tokens, State& st) const {
    st.stage_ms.fill(0.0);

    embed(new_tokens, st);

    for (size_t layer = 0; layer < blocks.size(); ++layer) {
        attention(blocks[layer], layer, st);
        mlp(blocks[layer], st);
    }

    compute_logits(st);

    // every layer has now cached these tokens
    st.cached += st.T;
}

void Model::embed(const std::vector<size_t>& new_tokens, State& st) const {
    if (new_tokens.empty()) { throw std::runtime_error("[MODEL] ERROR: NO TOKENS"); }
    if (st.cached + new_tokens.size() > MAX_TOKENS) { throw std::runtime_error("[MODEL] ERROR: TOO MANY TOKENS"); }

    for (size_t i = 0; i < new_tokens.size(); ++i) {
        if (new_tokens[i] >= wte.shape[0]) { throw std::runtime_error("[MODEL] ERROR: INVALID TOKEN ID"); }

        const float* token_row = wte.data + new_tokens[i] * INPUT_SIZE;
        const float* pos_row = wpe.data + (st.cached + i) * INPUT_SIZE;
        float* x_row = st.x.data() + i * INPUT_SIZE;

        for (size_t j = 0; j < INPUT_SIZE; ++j) x_row[j] = token_row[j] + pos_row[j];
    }

    st.T = new_tokens.size();
}

void Model::attention(const Block& block, size_t layer, State& st) {
    assert(layer < NUM_LAYERS);
    const size_t T = st.T;
    const size_t cached = st.cached;

    // views of the rows in use
    Tensor x{st.x.data(), {T, INPUT_SIZE}};
    Tensor tmp{st.tmp.data(), {T, INPUT_SIZE}};
    Tensor qkv{st.qkv.data(), {T, 3 * INPUT_SIZE}};
    Tensor attn_out{st.attn_out.data(), {T, INPUT_SIZE}};

    layernorm(x, block.ln_1_weight, block.ln_1_bias, tmp);

    // one multiply makes the query, key and value for every new token
    {
        StageTimer timer(st, ATTN_MATMUL);
        matmul(tmp, block.c_attn_weight, qkv);
    }
    add_bias(qkv, block.c_attn_bias);

    // add the new keys and values to this layer's cache, after the earlier tokens
    float* k_layer = st.k_cache.data() + layer * MAX_TOKENS * INPUT_SIZE;
    float* v_layer = st.v_cache.data() + layer * MAX_TOKENS * INPUT_SIZE;

    for (size_t i = 0; i < T; ++i) {
        const float* k_new = qkv.data + i * 3 * INPUT_SIZE + INPUT_SIZE;
        const float* v_new = k_new + INPUT_SIZE;
        std::copy(k_new, k_new + INPUT_SIZE, k_layer + (cached + i) * INPUT_SIZE);
        std::copy(v_new, v_new + INPUT_SIZE, v_layer + (cached + i) * INPUT_SIZE);
    }

    std::fill(attn_out.data, attn_out.data + T * INPUT_SIZE, 0.0f);

    const float scale = 1.0f / std::sqrt(static_cast<float>(HEAD_SIZE));

    {
        StageTimer timer(st, ATTN_HEADS);

        // Every head of every new token is its own task: they only read the cache, and each
        // one writes its own 64-wide slice of the output.
        // Later tokens look back at more text, so chunks are kept small enough for threads
        // that finish early to take more.
        const size_t chunk = std::max<size_t>(1, T / 8);
        parallel_for(NUM_HEADS * T, chunk, [&](size_t start, size_t end) {
            std::vector<float> scores(cached + T);

            for (size_t task = start; task < end; ++task) {
                const size_t h = task / T;
                const size_t i = task % T;

                const float* q_row = qkv.data + i * 3 * INPUT_SIZE + h * HEAD_SIZE;
                const float* k = k_layer + h * HEAD_SIZE;
                const float* v = v_layer + h * HEAD_SIZE;
                float* out_row = attn_out.data + i * INPUT_SIZE + h * HEAD_SIZE;

                // causal mask: a token only looks at itself and earlier tokens, cached or new
                const size_t visible = cached + i + 1;
                for (size_t j = 0; j < visible; ++j) {
                    scores[j] = dot(q_row, k + j * INPUT_SIZE, HEAD_SIZE) * scale;
                }
                softmax(scores.data(), visible);

                // weighted sum of the values
                for (size_t j = 0; j < visible; ++j) {
                    const float* v_row = v + j * INPUT_SIZE;
                    for (size_t d = 0; d < HEAD_SIZE; ++d) out_row[d] += scores[j] * v_row[d];
                }
            }
        });
    }

    // mix the heads back together, then add to x
    {
        StageTimer timer(st, ATTN_MATMUL);
        matmul(attn_out, block.attn_proj_weight, tmp);
    }
    add_bias(tmp, block.attn_proj_bias);

    for (size_t i = 0; i < T * INPUT_SIZE; ++i) x.data[i] += tmp.data[i];
}

void Model::mlp(const Block& block, State& st) {
    const size_t T = st.T;

    // views of the rows in use
    Tensor x{st.x.data(), {T, INPUT_SIZE}};
    Tensor tmp{st.tmp.data(), {T, INPUT_SIZE}};
    Tensor hidden{st.hidden.data(), {T, HIDDEN_SIZE}};

    layernorm(x, block.ln_2_weight, block.ln_2_bias, tmp);

    // expand 768 -> 3072
    {
        StageTimer timer(st, MLP_MATMUL);
        matmul(tmp, block.mlp_fc_weight, hidden);
    }
    add_bias(hidden, block.mlp_fc_bias);

    {
        StageTimer timer(st, GELU);
        gelu(hidden.data, T * HIDDEN_SIZE);
    }

    // back down 3072 -> 768, then add to x
    {
        StageTimer timer(st, MLP_MATMUL);
        matmul(hidden, block.mlp_proj_weight, tmp);
    }
    add_bias(tmp, block.mlp_proj_bias);

    for (size_t i = 0; i < T * INPUT_SIZE; ++i) x.data[i] += tmp.data[i];
}

void Model::compute_logits(State& st) const {
    Tensor x{st.x.data(), {st.T, INPUT_SIZE}};
    layernorm(x, ln_f_weight, ln_f_bias, x);

    // GPT-2 reuses the token embeddings as its output layer
    Tensor last_row{x.data + (st.T - 1) * INPUT_SIZE, {1, INPUT_SIZE}};
    Tensor logits{st.logits.data(), {1, VOCAB_SIZE}};
    {
        StageTimer timer(st, LOGITS);
        matmul(last_row, output_weight, logits);
    }
}

void Model::layernorm(const Tensor& in, const Tensor& weight, const Tensor& bias, Tensor& out) {
    assert(in.shape.size() == 2 && out.shape == in.shape);
    assert(weight.shape.size() == 1 && weight.shape[0] == in.shape[1]);
    assert(bias.shape == weight.shape);

    constexpr float eps = 1e-5f;    // GPT-2's value, avoids dividing by zero

    const size_t rows = in.shape[0];
    const size_t cols = in.shape[1];

    for (size_t i = 0; i < rows; ++i) {
        const float* in_row = in.data + i * cols;
        float* out_row = out.data + i * cols;

        float mean = 0.0f;
        for (size_t j = 0; j < cols; ++j) mean += in_row[j];
        mean /= cols;

        float var = 0.0f;
        for (size_t j = 0; j < cols; ++j) {
            const float diff = in_row[j] - mean;
            var += diff * diff;
        }
        var /= cols;

        const float inv_std = 1.0f / std::sqrt(var + eps);

        for (size_t j = 0; j < cols; ++j) {
            out_row[j] = (in_row[j] - mean) * inv_std * weight.data[j] + bias.data[j];
        }
    }
}

void Model::softmax(float* row, size_t n) {
    assert(n > 0);

    // subtracting the max keeps exp() from overflowing, and doesn't change the result
    const float max = *std::max_element(row, row + n);

    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        row[i] = std::exp(row[i] - max);
        sum += row[i];
    }
    for (size_t i = 0; i < n; ++i) row[i] /= sum;
}

void Model::gelu(float* data, size_t n) {
    const float c = std::sqrt(2.0f / std::numbers::pi_v<float>);

    for (size_t i = 0; i < n; ++i) {
        const float v = data[i];
        data[i] = 0.5f * v * (1.0f + std::tanh(c * (v + 0.044715f * v * v * v)));
    }
}

void Model::add_bias(Tensor& t, const Tensor& bias) {
    assert(t.shape.size() == 2);
    assert(bias.shape.size() == 1 && bias.shape[0] == t.shape[1]);

    for (size_t i = 0; i < t.shape[0]; ++i) {
        float* row = t.data + i * t.shape[1];
        for (size_t j = 0; j < t.shape[1]; ++j) row[j] += bias.data[j];
    }
}

void Model::matmul(const Tensor& a, const WeightMatrix& b_t, Tensor& out) {
    assert(a.shape.size() == 2 && b_t.shape.size() == 2 && out.shape.size() == 2);
    assert(a.shape[1] == b_t.shape[1]);
    assert(out.shape[0] == a.shape[0] && out.shape[1] == b_t.shape[0]);

    const size_t n = a.shape[0];
    const size_t m = a.shape[1];
    const size_t p = b_t.shape[0];

    // each thread takes 32 output columns at a time. no two threads write the same
    // output, so they don't need to coordinate
    parallel_for(p, 32, [&](size_t start, size_t end) {
        for (size_t j = start; j < end; ++j) {
            const half* b_row = b_t.data.data() + j * m;
            for (size_t i = 0; i < n; ++i) out.data[i * p + j] = dot(a.data + i * m, b_row, m);
        }
    });
}
