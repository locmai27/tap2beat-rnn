"""Command-line entry points: prepare, train, and generate."""

import argparse
import json
from pathlib import Path

import torch

from tap2beat.audio import export_midi, render_audio
from tap2beat.data import prepare
from tap2beat.train import load_model, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--data", type=Path, default=Path("data"))
    training = commands.add_parser("train")
    training.add_argument("--data", type=Path, default=Path("data/prepared.npz"))
    training.add_argument("--output", type=Path, default=Path("runs/main"))
    training.add_argument("--epochs", type=int, default=20)
    training.add_argument("--seed", type=int, default=42)
    generate = commands.add_parser("generate")
    generate.add_argument("--checkpoint", type=Path, default=Path("runs/main/best.pt"))
    generate.add_argument("--taps", required=True, help="Exactly 32 binary digits; spaces allowed")
    generate.add_argument("--output", type=Path, default=Path("runs/generated.mid"))
    generate.add_argument("--bpm", type=int, default=120)
    generate.add_argument("--temperature", type=float, default=0.0)
    generate.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps(prepare(args.data), indent=2))
    elif args.command == "train":
        print(json.dumps(train(args.data, args.output, args.epochs, args.seed), indent=2))
    else:
        taps = "".join(args.taps.split())
        if len(taps) != 32 or set(taps) - {"0", "1"}:
            parser.error("--taps must contain exactly 32 binary digits")
        torch.manual_seed(args.seed)
        torch.set_num_threads(4)
        tokens = (
            load_model(args.checkpoint)
            .generate(torch.tensor([[int(t) for t in taps]]), args.temperature)[0]
            .tolist()
        )
        export_midi(tokens, args.output, args.bpm)
        render_audio(tokens, args.output.with_suffix(".wav"), args.bpm)
        print(json.dumps({"tokens": tokens, "midi": str(args.output)}))


if __name__ == "__main__":
    main()
