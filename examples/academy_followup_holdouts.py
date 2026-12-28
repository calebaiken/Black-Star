"""Author one fresh, externally sealed panel. Run with python -I outside the checkout."""

import argparse
import hashlib
import json
import random
import secrets
from pathlib import Path

VERSION = "academy-panel-1"


def external(path):
    path = Path(path).resolve()
    if path.is_relative_to(Path(__file__).resolve().parents[1]) or any(
        (parent / ".git" / "HEAD").is_file() or (parent / ".git").is_file()
        for parent in (path, *path.parents)
    ):
        raise ValueError("keep the panel outside all checkouts")
    return path


def generate(panel, key):
    """Regenerate public support bounds independently, never consume model outputs."""
    parity = ("A", "B").index(panel)
    rng = random.Random(int(key, 16))
    rows = []

    def sample(pool, k):
        return rng.sample(pool[parity::2], k)

    def emit(split, text, value):
        rows.append({"split": split, "prompt": text, "answer": str(value)})

    def linear(split, pair, root):
        a, b = pair
        emit(split, f"solve {a}*x+{b}={sum([root] * a, b)}", root)

    def diff(split, a, n, b, v="x", order=0):
        p = f"{v}**{n}"
        text = (f"{a}*{p}+{b}", f"{p}*{a}+{b}", f"{b}+{p}*{a}", f"{b}+({p})*{a}")[order]
        emit(split, f"diff {text}", f"{sum([a] * n)}*{v}**{n - 1}")

    # Remove all eight consumed pairs per sum and small legacy addition inputs.
    for total in range(27, 55):
        if total % 5:
            pool = [(i, total - i) for i in range(40) if i < total - i < 40]
            random.Random(f"summands/23018/{total}").shuffle(pool)
            for a, b in sample([p for p in pool[8:] if p[1] >= 20], 2):
                emit("parameter", f"{a}+{b}", total)
    # Coefficient blocks from the original published Latin diagonals.
    old = random.Random("linear/23018")
    u, v, d = (old.sample(range(1, 11), 10) for _ in range(3))
    pairs = [(a, v[(i + shift) % 10]) for shift in d for i, a in enumerate(u)]
    for pair in sample(pairs[36:], 12):
        for root in range(70, 85, 2):
            linear("parameter", pair, root)
    available = [i for i in range(110, 158) if i % 6 != 5]
    random.Random("power/23018").shuffle(available)
    for n in range(2, 7):
        i = (n - 2) * 8
        for a in sample((available[i:] + available[:i])[28:], 5):
            diff("parameter", a, n, 3)

    # New answers and larger operands. This shift is deliberately joint.
    for total in range(113, 129):
        for a in sample([j for j in range(40, 90) if j < total - j < 90], 2):
            emit("scalar_shift", f"{a}+{total - a}", total)
    for root in range(97, 113):
        for pair in sample(pairs[:20], 2):
            linear("scalar_shift", pair, root)

    # Two sizes per suffix, nine powers, three offsets, four orders, two variables.
    for suffix in sample(list(range(10, 90)), 16):
        for a in (200 + suffix, 2000 + suffix):
            for n in range(4, 13):
                other = n + 3 if n < 7 else 4 + (n - 7) % 3
                for b in (3, other, 314):
                    for order in range(4):
                        for variable in ("x", "y"):
                            diff("factorial", a, n, b, variable, order)
    rng.shuffle(rows)
    return rows


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def create(directory, panel, key=None):
    root = external(directory)
    key = secrets.token_hex(16) if key is None else key
    if len(key) != 32 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("expected 128-bit lowercase hexadecimal key")
    rows = generate(panel, key)
    raw = "".join(
        json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows
    ).encode()
    commitment = {
        "version": VERSION,
        "panel": panel,
        "rows": len(rows),
        "author_sha256": digest(Path(__file__).read_text(encoding="utf-8").encode()),
        "key_sha256": digest(key.encode()),
        "rows_sha256": digest(raw),
    }
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name, content in (
        ("panel.seed", key.encode()),
        ("panel.jsonl", raw),
        ("commitment.json", (json.dumps(commitment, sort_keys=True, indent=2) + "\n").encode()),
    ):
        with (root / name).open("xb") as f:
            f.write(content)
    return commitment


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("A", "B"))
    p.add_argument("directory", type=Path)
    p.add_argument("--key-file", type=Path)
    args = p.parse_args()
    external(Path.cwd())
    key = external(args.key_file).read_text(encoding="ascii").strip() if args.key_file else None
    print(json.dumps(create(args.directory, args.panel, key), sort_keys=True))
