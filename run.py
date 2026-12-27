"""Generate text: .venv/bin/python run.py [-n new_tokens] [-l label] [-t threads] "prompt" """

import argparse
import subprocess

from tokenizer import decode, encode

parser = argparse.ArgumentParser()
parser.add_argument("prompt")
parser.add_argument("-n", default="20", help="how many tokens to generate")
parser.add_argument("-l", default="unlabeled", help="name for this run in timings.csv")
parser.add_argument("-t", help="number of threads (default: one per CPU core)")
args = parser.parse_args()

cmd = ["./main", "-n", args.n, "-l", args.l, *(["-t", args.t] if args.t else []), *map(str, encode(args.prompt))]
out = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True).stdout

for line in out.splitlines():
    if line.startswith("[MAIN] TOKENS:"):
        print(decode([int(t) for t in line.split(":")[1].split()]))
    elif line.startswith("[MAIN]"):
        print(line)
