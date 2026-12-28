"""Train a model from scratch with python -m src.train."""

from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from src.config import hydra_cli


@hydra_cli
def main(config: DictConfig) -> None:
    from src.training import run_training

    summary = run_training(OmegaConf.to_container(config, resolve=True))
    print(summary)
    config_path = Path(summary["last_checkpoint"]).with_name("config.yaml")
    print("\nResolved training config:")
    print(config_path.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
