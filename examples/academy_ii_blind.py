"""External Academy II authoring process, standard library only.

Run from outside the checkout. Only commitment.json belongs in a repository.
The seed, evaluation questions, labels and individual blind outputs stay external.
"""

import argparse
import hashlib
import json
import random
import secrets
from pathlib import Path

VERSION = "independent-academy-1"


def generate(key):
    # This sampler uses no Black Star partition functions, parsing code or model.
    # Reserved ranges are part of the published design, not read from train rows.
    rng = random.Random(int(key, 16))
    items = []

    def add(base, answer, syntax):
        items.append({"prompt": base, "answer": answer, "split": "blind", "anchor": ""})
        items.append(
            {"prompt": syntax, "answer": answer, "split": "blind_syntax", "anchor": base}
        )
        if "x" in base:
            items.append(
                {
                    "prompt": base.replace("x", "z"),
                    "answer": answer.replace("x", "z"),
                    "split": "blind_rename",
                    "anchor": base,
                }
            )

    for total in range(60, 69):
        options = [(a, total - a) for a in range(40) if a < total - a <= 39]
        for a, b in rng.sample(options, 4):
            add(f"{a}+{b}", str(total), f"({b})+({a})")
    for root in range(85, 97):
        for pair in rng.sample(range(100), 3):
            a, b = divmod(pair, 10)
            a, b = a + 1, b + 1
            c = b + sum([root] * a)
            add(f"solve {a}*x+{b}={c}", str(root), f"solve {b}+x*{a}={c}")
    for n in (7, 8, 9):
        for a in rng.sample([v for v in range(134, 158) if v % 6 != 5], 12):
            add(f"diff {a}*x**{n}+3", f"{sum([a] * n)}*x**{n - 1}", f"diff 3+x**{n}*{a}")
    rng.shuffle(items)
    return items


def external(path):
    path = Path(path).resolve()
    checkout = Path(__file__).resolve().parents[1]
    if path.is_relative_to(checkout) or any(
        (p / ".git" / "HEAD").is_file() or (p / ".git").is_file() for p in (path, *path.parents)
    ):
        raise ValueError("blind data must stay outside the repository")
    return path


def create(directory, key=None):
    directory = external(directory)
    key = secrets.token_hex(16) if key is None else key
    if len(key) != 32 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("invalid external key")
    data = generate(key)
    raw = "".join(
        json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in data
    ).encode()
    commitment = {
        "generator": VERSION,
        "author_sha256": hashlib.sha256(
            Path(__file__).read_text(encoding="utf-8").encode()
        ).hexdigest(),
        "rows": len(data),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "seed_sha256": hashlib.sha256(key.encode()).hexdigest(),
    }
    directory.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name, content in (
        ("blind.seed", key.encode()),
        ("blind.jsonl", raw),
        ("commitment.json", (json.dumps(commitment, sort_keys=True, indent=2) + "\n").encode()),
    ):
        with (directory / name).open("xb") as f:
            f.write(content)
    return commitment


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed-file", type=Path, help="rebuild a released sample outside Git")
    args = parser.parse_args()
    external(Path.cwd())
    key = (
        external(args.seed_file).read_text(encoding="ascii").strip() if args.seed_file else None
    )
    print(json.dumps(create(args.directory, key), indent=2))
