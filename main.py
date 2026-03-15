from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from trainer import train_and_evaluate


def load_config(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    train_and_evaluate(cfg=cfg, episodes=args.episodes, logger=print)


if __name__ == "__main__":
    main()
