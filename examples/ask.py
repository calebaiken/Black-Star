"""Generate a single answer. No reference is given to the model."""

import argparse
from pathlib import Path

import torch

from blackstar.nano import generate, load, verify

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--reference")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = load(args.checkpoint)
    answer = generate(model, [args.prompt])[0]
    print("Generated", repr(answer))
    if args.reference is not None:
        print("SENTINEL", verify(answer, args.reference))
