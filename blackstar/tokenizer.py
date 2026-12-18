"""Lossless UTF-8 tokenizer with atomic scientific notation and isolated control IDs."""

import re


class ScientificTokenizer:
    PAD, BOS, SEP, EOS = range(4)
    VERSION = "science-bytes-1"
    symbols = (
        r"\frac",
        r"\sqrt",
        r"\partial",
        r"\int",
        r"\sum",
        r"\alpha",
        r"\mu",
        r"\nu",
        "∂",
        "∫",
        "∇",
        "π",
        "ℏ",
        "Δ",
        "θ",
        "√",
        "≤",
        "≥",
        "→",
        "±",
        "×",
        "**",
        "==",
        "<=",
        ">=",
        "!=",
        "->",
        "d/dx",
        "solve",
        "diff",
    )
    _pattern = re.compile("(" + "|".join(map(re.escape, symbols)) + ")")
    vocab_size = 260 + len(symbols)

    @classmethod
    def encode(cls, text: str) -> list[int]:
        ids = []
        for i, chunk in enumerate(cls._pattern.split(text)):
            if i % 2:
                ids.append(260 + cls.symbols.index(chunk))
            else:
                ids.extend(4 + byte for byte in chunk.encode("utf-8"))
        return ids

    @classmethod
    def decode(cls, ids) -> str:
        data = bytearray()
        for value in ids:
            i = int(value)
            if 4 <= i < 260:
                data.append(i - 4)
            elif 260 <= i < cls.vocab_size:
                data.extend(cls.symbols[i - 260].encode("utf-8"))
            else:
                raise ValueError("unexpected control or invalid token")
        return data.decode("utf-8")
