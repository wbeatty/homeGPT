#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "model.hpp"
#include "loader.hpp"
#include "threads.hpp"

constexpr const char* file_name = "./model.safetensors";
constexpr const char* timings_name = "./timings.csv";
constexpr const char* token_timings_name = "./token_timings.csv";
constexpr const char* stage_timings_name = "./stage_timings.csv";
constexpr size_t END_OF_TEXT = 50256;

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// open a csv to add rows to, writing the header first if it's a new file
static std::ofstream open_csv(const char* name, const char* header) {
    const bool is_new = !std::filesystem::exists(name);
    std::ofstream file(name, std::ios::app);
    if (!file) { throw std::runtime_error("[MAIN] ERROR: UNABLE TO OPEN TIMINGS FILE"); }
    if (is_new) file << header << '\n';
    return file;
}

// save this run so it can be compared as we optimize:
// one row for the run in timings.csv, one row per new token in token_timings.csv, and
// one row per stage of each token in stage_timings.csv
static void log_timing(std::string label, size_t prompt_tokens,
                       const std::vector<double>& token_ms,
                       const std::vector<std::array<double, NUM_STAGES>>& stage_ms, double total_ms) {
    const size_t new_tokens = token_ms.size();

    char time_str[32];
    const std::time_t now = std::time(nullptr);
    std::strftime(time_str, sizeof(time_str), "%Y-%m-%d %H:%M:%S", std::localtime(&now));

    std::replace(label.begin(), label.end(), ',', ' ');    // a comma would break the csv

    std::ofstream runs = open_csv(timings_name,
        "time,label,prompt_tokens,new_tokens,first_token_ms,total_ms,ms_per_token");
    runs << time_str << ',' << label << ',' << prompt_tokens << ',' << new_tokens << ','
         << token_ms[0] << ',' << total_ms << ',' << total_ms / new_tokens << '\n';

    std::ofstream per_token = open_csv(token_timings_name,
        "time,label,prompt_tokens,new_tokens,token_index,ms");
    for (size_t i = 0; i < new_tokens; ++i) {
        per_token << time_str << ',' << label << ',' << prompt_tokens << ',' << new_tokens << ','
                  << i << ',' << token_ms[i] << '\n';
    }

    std::ofstream per_stage = open_csv(stage_timings_name,
        "time,label,prompt_tokens,new_tokens,token_index,stage,ms");
    for (size_t i = 0; i < new_tokens; ++i) {
        const auto write_row = [&](const char* stage, double ms) {
            per_stage << time_str << ',' << label << ',' << prompt_tokens << ',' << new_tokens << ','
                      << i << ',' << stage << ',' << ms << '\n';
        };

        double other = token_ms[i];
        for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
            write_row(STAGE_NAMES[stage], stage_ms[i][stage]);
            other -= stage_ms[i][stage];
        }
        write_row("other", other);
    }
}

// usage: ./main [-n new_tokens] [-l label] [-t threads] token_id...
int main(int argc, char *argv[]) {
    size_t max_new = 20;
    std::string label = "unlabeled";
    std::vector<size_t> tokens;    // token ids, as printed by tokenizer.py

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-n" && i + 1 < argc) max_new = std::stoul(argv[++i]);
        else if (arg == "-l" && i + 1 < argc) label = argv[++i];
        else if (arg == "-t" && i + 1 < argc) set_num_threads(std::stoul(argv[++i]));
        else tokens.push_back(std::stoul(arg));
    }

    if (tokens.empty() || max_new == 0) {
        throw std::runtime_error("[MAIN] ERROR: INVALID CLI INPUT FORMAT");
    }

    // open the weights file
    Loader ld(file_name);

    if (!ld.open_file()) { throw std::runtime_error("[MAIN] ERROR: UNABLE TO OPEN FILE"); }
    if (!ld.parse_file()) { throw std::runtime_error("[MAIN] ERROR: UNABLE TO PARSE FILE"); }

    std::unique_ptr<Model> model = ld.model();
    if (model->map == nullptr) { throw std::runtime_error("[MAIN] ERROR: MODEL NOT CREATED"); }

    State st;

    // madvise
    ld.prep();

    // generate: run the model, append the most likely next token, repeat.
    // the first pass takes the whole prompt, then the KV cache lets us pass only the new token
    const size_t prompt_tokens = tokens.size();
    std::vector<size_t> new_tokens = tokens;
    std::vector<double> token_ms;    // how long each new token took
    token_ms.reserve(max_new);
    std::vector<std::array<double, NUM_STAGES>> stage_ms;    // and how long each stage of it took
    stage_ms.reserve(max_new);

    const Clock::time_point start = Clock::now();

    while (token_ms.size() < max_new) {
        const Clock::time_point token_start = Clock::now();

        model->forward(new_tokens, st);

        const size_t next = std::max_element(st.logits.begin(), st.logits.end()) - st.logits.begin();
        tokens.push_back(next);
        new_tokens = {next};
        token_ms.push_back(ms_since(token_start));
        stage_ms.push_back(st.stage_ms);

        if (next == END_OF_TEXT || tokens.size() > MAX_TOKENS) break;
    }

    const double total_ms = ms_since(start);

    std::cout << "[MAIN] TOKENS:";
    for (size_t token : tokens) std::cout << ' ' << token;
    std::cout << '\n';

    std::printf("[MAIN] INFERENCE: %.1f ms total | %.1f ms first token | %.1f ms/token | %zu prompt + %zu new tokens\n",
                total_ms, token_ms[0], total_ms / token_ms.size(), prompt_tokens, token_ms.size());

    log_timing(label, prompt_tokens, token_ms, stage_ms, total_ms);

    return 0;
}
