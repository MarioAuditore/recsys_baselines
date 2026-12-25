"""Aggregate saved evaluation results with python -m src.report."""

import sys
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from src.config import hydra_cli


@hydra_cli
def main(config: DictConfig) -> None:
    from src.reporting import report

    options = OmegaConf.to_container(config.reporting, resolve=True)
    summary = report(**options, overwrite=config.output.overwrite)
    if summary["setup_mismatches"]:
        details = Path(summary["output_dir"]) / "metrics.md"
        print(f"Setup mismatches are listed in {details}", file=sys.stderr)
    print(summary)


if __name__ == "__main__":
    main()
