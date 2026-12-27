#include "model.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numbers>
#include <stdexcept>

float dot(const float* a, const float* b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

void Model::forward(const std::vector<size_t>& tokens, State& st) const {
    embed(tokens, st);

    for (const Block& block : blocks) {
        attention(block, st);
        mlp(block, st);
    }

    compute_logits(st);
}

void Model::embed(const std::vector<size_t>& tokens, State& st) const {
    if (tokens.empty()) { throw std::runtime_error("[MODEL] ERROR: NO TOKENS"); }
    if (tokens.size() > MAX_TOKENS) { throw std::runtime_error("[MODEL] ERROR: TOO MANY TOKENS"); }

    for (size_t pos = 0; pos < tokens.size(); ++pos) {
        if (tokens[pos] >= wte.shape[0]) { throw std::runtime_error("[MODEL] ERROR: INVALID TOKEN ID"); }

        const float* token_row = wte.data + tokens[pos] * INPUT_SIZE;
        const float* pos_row = wpe.data + pos * INPUT_SIZE;
        float* x_row = st.x.data() + pos * INPUT_SIZE;

        for (size_t j = 0; j < INPUT_SIZE; ++j) x_row[j] = token_row[j] + pos_row[j];
    }

    st.T = tokens.size();
}

void Model::attention(const Block& block, State& st) {
    const size_t T = st.T;

    // views of the rows in use
    Tensor x{st.x.data(), {T, INPUT_SIZE}};
    Tensor tmp{st.tmp.data(), {T, INPUT_SIZE}};
    Tensor qkv{st.qkv.data(), {T, 3 * INPUT_SIZE}};
    Tensor attn_out{st.attn_out.data(), {T, INPUT_SIZE}};

    layernorm(x, block.ln_1_weight, block.ln_1_bias, tmp);

    // one multiply makes the query, key and value for every token
    matmul(tmp, block.c_attn_weight, qkv);
    add_bias(qkv, block.c_attn_bias);

    std::fill(attn_out.data, attn_out.data + T * INPUT_SIZE, 0.0f);

    const float scale = 1.0f / std::sqrt(static_cast<float>(HEAD_SIZE));
    std::vector<float> scores(T);

    // each head works on its own 64-wide slice of the query, key, value and output
    for (size_t h = 0; h < NUM_HEADS; ++h) {
        const float* q = qkv.data + h * HEAD_SIZE;
        const float* k = q + INPUT_SIZE;
        const float* v = k + INPUT_SIZE;

        for (size_t i = 0; i < T; ++i) {
            const float* q_row = q + i * 3 * INPUT_SIZE;
            float* out_row = attn_out.data + i * INPUT_SIZE + h * HEAD_SIZE;

            // causal mask: token i only looks at itself and earlier tokens (j <= i)
            for (size_t j = 0; j <= i; ++j) {
                scores[j] = dot(q_row, k + j * 3 * INPUT_SIZE, HEAD_SIZE) * scale;
            }
            softmax(scores.data(), i + 1);

            // weighted sum of the values
            for (size_t j = 0; j <= i; ++j) {
                const float* v_row = v + j * 3 * INPUT_SIZE;
                for (size_t d = 0; d < HEAD_SIZE; ++d) out_row[d] += scores[j] * v_row[d];
            }
        }
    }

    // mix the heads back together, then add to x
    matmul(attn_out, block.attn_proj_weight, tmp);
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
    matmul(tmp, block.mlp_fc_weight, hidden);
    add_bias(hidden, block.mlp_fc_bias);

    gelu(hidden.data, T * HIDDEN_SIZE);

    // back down 3072 -> 768, then add to x
    matmul(hidden, block.mlp_proj_weight, tmp);
    add_bias(tmp, block.mlp_proj_bias);

    for (size_t i = 0; i < T * INPUT_SIZE; ++i) x.data[i] += tmp.data[i];
}

void Model::compute_logits(State& st) const {
    Tensor x{st.x.data(), {st.T, INPUT_SIZE}};
    layernorm(x, ln_f_weight, ln_f_bias, x);

    // GPT-2 reuses the token embeddings as its output layer
    const float* last_row = x.data + (st.T - 1) * INPUT_SIZE;
    for (size_t i = 0; i < VOCAB_SIZE; ++i) {
        st.logits[i] = dot(last_row, wte.data + i * INPUT_SIZE, INPUT_SIZE);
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

// Data is row-major (last index is contiguous in memory), so each index is
// scaled by the product of the dimensions after it.

void Model::matmul(const Tensor& a, const Tensor& b, Tensor& out) {
    assert(a.shape.size() == 2 && b.shape.size() == 2 && out.shape.size() == 2);
    assert(a.shape[1] == b.shape[0]);
    assert(out.shape[0] == a.shape[0] && out.shape[1] == b.shape[1]);

    const size_t n = a.shape[0];
    const size_t m = a.shape[1];
    const size_t p = b.shape[1];

    std::fill(out.data, out.data + n * p, 0.0f);

    // i-k-j order: the inner loop walks along a row of b and a row of out, so
    // memory is read in order instead of jumping a whole row on every step
    for (size_t i = 0; i < n; ++i) {
        const float* a_row = a.data + i * m;
        float* out_row = out.data + i * p;

        for (size_t k = 0; k < m; ++k) {
            const float a_ik = a_row[k];
            const float* b_row = b.data + k * p;

            for (size_t j = 0; j < p; ++j) out_row[j] += a_ik * b_row[j];
        }
    }
}
