"""Train a model from scratch with python -m src.train."""

from omegaconf import DictConfig, OmegaConf

from src.config import hydra_cli


@hydra_cli
def main(config: DictConfig) -> None:
    from src.training import run_training

    print(run_training(OmegaConf.to_container(config, resolve=True)))


if __name__ == "__main__":
    main()
