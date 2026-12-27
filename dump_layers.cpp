// Runs the model one layer at a time and writes each layer's output to a file as
// raw floats, for test_layers.py to check.
// usage: ./dump_layers out_file token_id...

#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "loader.hpp"
#include "model.hpp"

static void write(std::ofstream& file, const std::vector<float>& data, size_t n) {
    file.write(reinterpret_cast<const char*>(data.data()), n * sizeof(float));
}

int main(int argc, char* argv[]) {
    if (argc < 3) { throw std::runtime_error("[DUMP] ERROR: INVALID CLI INPUT FORMAT"); }

    std::vector<size_t> tokens;
    for (int i = 2; i < argc; ++i) tokens.push_back(std::stoul(argv[i]));

    Loader ld("./model.safetensors");
    if (!ld.open_file() || !ld.parse_file()) { throw std::runtime_error("[DUMP] ERROR: UNABLE TO LOAD FILE"); }
    std::unique_ptr<Model> model = ld.model();

    std::ofstream file(argv[1], std::ios::binary);
    State st;

    // same steps as Model::forward, saving x after each one
    model->embed(tokens, st);
    const size_t n = st.T * INPUT_SIZE;
    write(file, st.x, n);

    for (const Block& block : model->blocks) {
        Model::attention(block, st);
        write(file, st.x, n);
        Model::mlp(block, st);
        write(file, st.x, n);
    }

    model->compute_logits(st);
    write(file, st.x, n);
    write(file, st.logits, VOCAB_SIZE);

    // and the real forward(), to check it runs the same steps
    model->forward(tokens, st);
    write(file, st.logits, VOCAB_SIZE);

    if (!file) { throw std::runtime_error("[DUMP] ERROR: UNABLE TO WRITE FILE"); }
    return 0;
}
