"""Check every layer of the C++ model against a plain NumPy GPT-2.

Run with `make test`. The NumPy version uses 64-bit floats, so it is the more
accurate of the two, and small differences are rounding in the C++ version.

The C++ model stores its matmul weights in 16 bits, so the NumPy version rounds them the
same way for the layer check. The logits are also compared with full-precision weights,
to show what that rounding costs.
"""

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

WEIGHTS = "model.safetensors"
LAYERS, HEADS, WIDTH, VOCAB = 12, 12, 768, 50257

# a value passes if |cpp - numpy| <= ATOL + RTOL * |numpy|
ATOL, RTOL = 1e-3, 1e-4

FRANCE = [464, 3139, 286, 4881, 318]
MIXED = [(i * 7919 + 13) % VOCAB for i in range(64)]

# name: (tokens, how many go in together before the rest go one at a time)
# the NumPy version has no cache, so the cached cases check the cache gives the same answer
CASES = {
    "one token": ([15496], 1),
    "The capital of France is": (FRANCE, 5),
    "The capital of France is, cached": (FRANCE, 1),
    "64 mixed tokens": (MIXED, 64),
    "64 mixed tokens, last 44 cached": (MIXED, 20),
}


def load_weights():
    raw = np.memmap(WEIGHTS, dtype=np.uint8, mode="r")
    header_size = int.from_bytes(raw[:8].tobytes(), "little")
    header = json.loads(raw[8 : 8 + header_size].tobytes())
    weights = {}
    for name, info in header.items():
        if name == "__metadata__" or name.endswith(".attn.bias"):
            continue
        start, end = (8 + header_size + o for o in info["data_offsets"])
        values = np.frombuffer(raw[start:end].tobytes(), dtype="<f4")
        weights[name] = values.reshape(info["shape"]).astype(np.float64)
    return weights


def round_weights(w):
    """The weights the C++ model uses: 16-bit for matmul, unchanged for the rest."""
    rounded = dict(w)
    for name, values in w.items():
        if name.endswith((".c_attn.weight", ".c_proj.weight", ".c_fc.weight")):
            rounded[name] = values.astype(np.float16).astype(np.float64)
    rounded["output.weight"] = w["wte.weight"].astype(np.float16).astype(np.float64)
    return rounded


def layernorm(x, w, name):
    x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
    return x * w[name + ".weight"] + w[name + ".bias"]


def linear(x, w, name):
    return x @ w[name + ".weight"] + w[name + ".bias"]


def attention(x, w, name):
    T = len(x)
    q, k, v = np.split(linear(x, w, name + ".c_attn"), 3, axis=-1)
    q, k, v = (m.reshape(T, HEADS, -1).transpose(1, 0, 2) for m in (q, k, v))
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(WIDTH // HEADS)
    scores[:, np.triu(np.ones((T, T), dtype=bool), 1)] = -np.inf
    probs = np.exp(scores - scores.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    return linear((probs @ v).transpose(1, 0, 2).reshape(T, WIDTH), w, name + ".c_proj")


def mlp(x, w, name):
    h = linear(x, w, name + ".c_fc")
    h = 0.5 * h * (1 + np.tanh(np.sqrt(2 / np.pi) * (h + 0.044715 * h**3)))
    return linear(h, w, name + ".c_proj")


def numpy_layers(tokens, w):
    """Yield (layer name, output) in the order dump_layers.cpp writes them."""
    x = w["wte.weight"][tokens] + w["wpe.weight"][: len(tokens)]
    yield "embed", x
    for i in range(LAYERS):
        x = x + attention(layernorm(x, w, f"h.{i}.ln_1"), w, f"h.{i}.attn")
        yield f"block {i} attention", x
        x = x + mlp(layernorm(x, w, f"h.{i}.ln_2"), w, f"h.{i}.mlp")
        yield f"block {i} mlp", x
    x = layernorm(x, w, "ln_f")
    yield "final layernorm", x
    logits = w["output.weight"] @ x[-1]
    yield "logits", logits
    yield "logits (forward)", logits


def cpp_output(tokens, prompt_size):
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "layers.bin")
        subprocess.run(["./dump_layers", path, str(prompt_size), *map(str, tokens)], check=True, stdout=subprocess.DEVNULL)
        return np.fromfile(path, dtype="<f4")


def main():
    full = load_weights()
    full["output.weight"] = full["wte.weight"]
    w = round_weights(full)
    failed = 0
    for case, (tokens, prompt_size) in CASES.items():
        print(f"\n{case} ({len(tokens)} tokens)")
        print(f"  {'layer':<20}{'max diff':>10}{'max value':>11}")
        cpp, pos = cpp_output(tokens, prompt_size), 0
        for name, want in numpy_layers(tokens, w):
            got = cpp[pos : pos + want.size].reshape(want.shape)
            pos += want.size
            diff = np.abs(got - want)
            ok = bool(np.all(diff <= ATOL + RTOL * np.abs(want)))    # nan fails too
            if name.startswith("logits"):
                ok = ok and got.argmax() == want.argmax()
            failed += not ok
            print(f"  {name:<20}{diff.max():>10.1e}{np.abs(want).max():>11.1f}  {'ok' if ok else 'FAIL'}")
        if pos != cpp.size:
            sys.exit(f"dump_layers wrote {cpp.size} values, expected {pos}")

        exact = dict(numpy_layers(tokens, full))["logits"]
        same = "same" if got.argmax() == exact.argmax() else "DIFFERENT"
        print(f"  16-bit rounding moves the logits by up to {np.abs(got - exact).max():.3f}, {same} top token")
    print(f"\n{failed} layers FAILED" if failed else "\nall layers match")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
