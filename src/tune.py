"""Run an Optuna study with python -m src.tune."""

from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from src.config import hydra_cli


@hydra_cli
def main(config: DictConfig) -> None:
    from src.tuning import tune

    overrides = HydraConfig.get().overrides.task if HydraConfig.initialized() else ()
    explicit_output = any(
        override.lstrip("+").partition("=")[0] in {"output", "output.dir"} for override in overrides
    )
    output_dir = config.output.dir if explicit_output else None
    print(tune(OmegaConf.to_container(config, resolve=True), output_dir=output_dir))


if __name__ == "__main__":
    main()
