import argparse
from pathlib import Path

from hardhat.config import DATA
from hardhat.data import prepare
from hardhat.training import train


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--archive", type=Path, default=DATA / "hard-hat.zip")
    prep.add_argument("--limit", type=int)
    training = commands.add_parser("train")
    training.add_argument("--epochs", type=int, default=20)
    training.add_argument("--imgsz", type=int, default=640)
    training.add_argument("--batch", type=int, default=8)
    training.add_argument("--device", default="cpu")
    training.add_argument("--name", default="yolov8n")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.archive, args.limit)
    else:
        train(args)
