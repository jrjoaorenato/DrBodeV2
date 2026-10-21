import logging
from typing import Any, Dict

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Manages application-wide settings with type validation.

    Attributes:
        LOG_LEVEL: The logging level for the application.
        PROMPT_TEMPLATE_DIR: The path for the jinja prompt templates.
        DELIRIUM_DATASET_PATH: The path for the Delirium dataset.
    """

    LOG_LEVEL: str = "INFO"
    PROMPT_TEMPLATE_DIR: str = ""
    DELIRIUM_DATASET_PATH: str = ""
    DELIRIUM_DATASET_TASK: str = "classification"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


def load_model_inventory(path: str = "models.yaml") -> Dict[str, Any]:
    """
    Loads and parses the model inventory from the specified YAML file.

    Args:
        path (str): The path to the models.yaml configuration file.

    Returns:
        A dictionary containing the model configurations.
    """
    logger = logging.getLogger(__name__)
    try:
        with open(path, "r") as f:
            inventory = yaml.safe_load(f)
            logger.info(f"Successfully loaded model inventory from '{path}'.")
            return inventory.get("models", {})
    except FileNotFoundError:
        logger.error(
            f"Model inventory file not found at '{path}'. Returning empty inventory."
        )
        return {}
    except yaml.YAMLError as e:
        logger.error(f"Error parsing YAML file '{path}': {e}")
        return {}


def setup_logging(log_level: str = "INFO") -> None:
    """
    Configures the application's logging system.

    Args:
        log_level (str): The minimum level of logs to capture.
    """
    log_level = log_level.upper()

    logging.basicConfig(
        level=settings.LOG_LEVEL,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.getLogger(__name__).info("Logging configured successfully.")


settings = Settings()
