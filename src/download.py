"""Download a configured dataset with python -m src.download."""

from omegaconf import DictConfig, OmegaConf

from src.config import hydra_cli


@hydra_cli
def main(config: DictConfig) -> None:
    from src.data.sources import download

    dataset = OmegaConf.to_container(config.dataset, resolve=True)
    print(download(dataset, config.output.overwrite))


if __name__ == "__main__":
    main()
