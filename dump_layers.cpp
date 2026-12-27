// Runs the model one layer at a time and writes each layer's output to a file as
// raw floats, for test_layers.py to check.
// The first prompt_size tokens go in together, then the rest go in one at a time
// through the KV cache, the same way main.cpp generates.
// usage: ./dump_layers out_file prompt_size token_id...

#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "loader.hpp"
#include "model.hpp"

static void append(std::vector<float>& out, const std::vector<float>& data, size_t n) {
    out.insert(out.end(), data.begin(), data.begin() + n);
}

static void write(std::ofstream& file, const std::vector<float>& data) {
    file.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
}

int main(int argc, char* argv[]) {
    if (argc < 4) { throw std::runtime_error("[DUMP] ERROR: INVALID CLI INPUT FORMAT"); }

    const size_t prompt_size = std::stoul(argv[2]);
    std::vector<size_t> tokens;
    for (int i = 3; i < argc; ++i) tokens.push_back(std::stoul(argv[i]));
    if (prompt_size == 0 || prompt_size > tokens.size()) { throw std::runtime_error("[DUMP] ERROR: INVALID PROMPT SIZE"); }

    // the tokens for each pass
    std::vector<std::vector<size_t>> passes{{tokens.begin(), tokens.begin() + prompt_size}};
    for (size_t i = prompt_size; i < tokens.size(); ++i) passes.push_back({tokens[i]});

    Loader ld("./model.safetensors");
    if (!ld.open_file() || !ld.parse_file()) { throw std::runtime_error("[DUMP] ERROR: UNABLE TO LOAD FILE"); }
    std::unique_ptr<Model> model = ld.model();

    // rows of x after each step, collected across passes:
    // embed, then attention and mlp for each block, then the final layernorm
    std::vector<std::vector<float>> layers(2 + 2 * model->blocks.size());
    State st;

    // same steps as Model::forward, saving x after each one
    for (const std::vector<size_t>& new_tokens : passes) {
        size_t step = 0;

        model->embed(new_tokens, st);
        const size_t n = st.T * INPUT_SIZE;
        append(layers[step++], st.x, n);

        for (size_t layer = 0; layer < model->blocks.size(); ++layer) {
            Model::attention(model->blocks[layer], layer, st);
            append(layers[step++], st.x, n);
            Model::mlp(model->blocks[layer], st);
            append(layers[step++], st.x, n);
        }

        model->compute_logits(st);
        append(layers[step++], st.x, n);

        st.cached += st.T;
    }

    // and the real forward(), to check it runs the same steps
    State st_forward;
    for (const std::vector<size_t>& new_tokens : passes) model->forward(new_tokens, st_forward);

    std::ofstream file(argv[1], std::ios::binary);
    for (const std::vector<float>& layer : layers) write(file, layer);
    write(file, st.logits);
    write(file, st_forward.logits);

    if (!file) { throw std::runtime_error("[DUMP] ERROR: UNABLE TO WRITE FILE"); }
    return 0;
}
