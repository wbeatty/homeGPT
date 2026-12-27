import sys

import tiktoken

enc = tiktoken.get_encoding("gpt2")


def encode(text: str) -> list[int]:
    return enc.encode(text)


def decode(tokens: list[int]) -> str:
    return enc.decode(tokens)


if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or ""
    print(" ".join(map(str, encode(text))))
