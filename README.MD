# homeGPT

GPT-2 (124M) inference written from scratch in C++. No ML libraries, CPU only.

## Setup

These steps are for macOS with [Homebrew](https://brew.sh).

1. Install the JSON library:

   ```bash
   brew install nlohmann-json
   ```

2. Download the GPT-2 weights (548 MB) into the project folder:

   ```bash
   curl -L -o model.safetensors https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors
   ```

3. Set up Python for the tokenizer:

   ```bash
   python3 -m venv .venv
   .venv/bin/pip install tiktoken
   ```

4. Build:

   ```bash
   make
   ```

`make test` and `make plot` use your regular `python3`, which needs NumPy and matplotlib.

## Usage

```bash
make run PROMPT="The capital of France is" N=20
```

| Command | What it does |
|---|---|
| `make run` | Generate `N` tokens from `PROMPT` |
| `make test` | Compare every layer with a NumPy version of GPT-2 |
| `make bench LABEL=name` | Time a fixed workload: 5 prompt tokens, 100 new tokens |
| `make plot` | Chart the benchmarks for each label |
| `make plot-stages` | Chart where the time goes within each token |

`run` and `bench` also take `THREADS=n`. The default is one thread per CPU core.

It always picks the most likely next token, so longer outputs tend to repeat themselves.

## Performance

Time per token on an Apple M3, from `make bench`:

| Version | Median | p99 |
|---|---|---|
| Baseline | 390 ms | 716 ms |
| + KV cache | 31.9 ms | 32.8 ms |
| + SIMD dot product | 11.7 ms | 12.9 ms |
| + Threaded matmul | 6.3 ms | 8.0 ms |
| + 16-bit weights | 3.7 ms | 4.6 ms |
| + Threaded attention heads | 3.4 ms | 4.3 ms |

### Time of each token

Without a KV cache, every token takes longer than the last. With one, the time stays nearly flat.

![Time of each token, in the order generated](token_order.png)

### Spread of token times

![Histogram of time per token for each version, with the median and p99 marked](timings.png)

### Where the time goes

Each stage's share of a token's time in the latest version. The three `matmul` stages, including the logits, take most of it.

![Share of time and histogram for each stage](stages.png)

## Thanks

[The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/) by Jay Alammar
