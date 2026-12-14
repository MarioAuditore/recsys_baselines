"""Prepare a configured dataset with python -m src.prepare."""

from omegaconf import DictConfig, OmegaConf

from src.config import hydra_cli


@hydra_cli
def main(config: DictConfig) -> None:
    from src.data import prepare

    dataset = OmegaConf.to_container(config.dataset, resolve=True)
    preparation = OmegaConf.to_container(config.preparation, resolve=True)
    print(prepare(dataset, preparation, config.output.overwrite))


if __name__ == "__main__":
    main()
