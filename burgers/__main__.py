"""Train and evaluate the Burgers operator, or render a held-out forecast."""
import argparse
from pathlib import Path

import torch

from .experiment import (REFERENCE, TEST_FIELDS, benchmark, forecasts, load_model,
                         save_checkpoint, train, verify, write_csv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train from scratch and save weights and metrics")
    training.add_argument("--output", type=Path, default=Path("runs/trained.json"))
    evaluation = commands.add_parser("evaluate", help="roll out all 128 held-out initial conditions")
    evaluation.add_argument("--checkpoint", type=Path, default=REFERENCE)
    evaluation.add_argument("--csv", type=Path)
    evaluation.add_argument("--verify", action="store_true", help="check against metrics stored with the weights")
    figure = commands.add_parser("figure", help="render the forecast, error fields and aggregate benchmark")
    figure.add_argument("--checkpoint", type=Path, default=REFERENCE)
    figure.add_argument("--case", type=int, default=0, metavar="0..127")
    figure.add_argument("--output", type=Path, default=Path("runs/forecast.png"))
    args = parser.parse_args()
    if args.command == "figure" and not 0 <= args.case < TEST_FIELDS:
        parser.error(f"--case must be between 0 and {TEST_FIELDS - 1}")
    torch.set_num_threads(2)
    if args.command == "train":
        model = train()
        rows = benchmark(*forecasts(model))
        save_checkpoint(args.output, model, rows)
        print(f"Saved checkpoint to {args.output}")
    else:
        model, artifact = load_model(args.checkpoint)
        fields = forecasts(model)
        rows = benchmark(*fields)
        if args.command == "figure":
            from .figure import plot_forecast
            plot_forecast(*fields, rows, args.case, args.output)
            print(f"Saved forecast to {args.output}")
            return
        if args.verify:
            verify(rows, artifact["benchmark"])
            print("All 24 benchmark values match the checkpoint within numerical tolerance.")
        if args.csv:
            write_csv(args.csv, rows)

    print("Step   Operator      Coarse   Persistence")
    for row in rows:
        print(f"{row['steps']:4} {row['operator']:10.3%} {row['coarse']:10.3%} {row['persistence']:13.3%}")


if __name__ == "__main__":
    main()
