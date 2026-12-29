import argparse
import logging
import os
from typing import Any, ClassVar

import yaml
from dotenv import load_dotenv

# Logging is configured once, in the entry points, via
# rag_ingestion.observability.setup_logging() — no basicConfig here.
logger = logging.getLogger("ConfigLoader")
load_dotenv()


class Config:
    """Singleton holding the application configuration."""

    # Self-referencing annotations must be quoted: class-body annotations are
    # evaluated eagerly, before the class name is bound.
    _instance: ClassVar["Config | None"] = None

    def __new__(cls) -> "Config":
        instance = cls._instance
        if instance is None:
            instance = cls._instance = super().__new__(cls)
            instance._load_config()
        return instance

    def _determine_profile(self) -> str:
        """
        Determines the profile in the following order:
        1. Command-line argument (--prof / --profile)
        2. Environment variable (APP_PROFILE)
        3. Default ('default')
        """
        # 1. Parse arguments (we use parse_known_args so it doesn't clash with the rest of the app)
        parser = argparse.ArgumentParser(
            add_help=False
        )  # add_help=False so we don't take over the -h flag
        parser.add_argument(
            "--prof", "--profile", dest="profile", type=str, help="Configuration profile name"
        )

        # Fetch the arguments, ignoring unknown ones (so the main app can keep its own flags)
        args, _ = parser.parse_known_args()

        if args.profile:
            logger.info(f"Detected profile from CLI arguments: {args.profile}")
            profile_arg: str = args.profile  # argparse Namespace attrs are Any
            return profile_arg

        # 2. Check the environment variable
        env_profile = os.getenv("APP_PROFILE")
        if env_profile:
            logger.info(f"Detected profile from environment variable: {env_profile}")
            return env_profile

        # 3. Default
        return "default"

    def _load_config(self) -> None:
        """Loads configuration: default.yaml + {profile}.yaml + ENV overrides."""

        # 1. Determine the paths
        base_dir = os.path.dirname(os.path.abspath(__file__))  # rag_ingestion/
        project_root = os.path.dirname(base_dir)  # project root
        config_dir = os.path.join(project_root, "config")

        # 2. Determine the profile
        profile = self._determine_profile()
        logger.info(f"Loading configuration for profile: {profile}")

        # 3. Load DEFAULT
        default_path = os.path.join(config_dir, "default.yaml")
        self._data = self._load_yaml(default_path)

        # 4. Load PROFILE specific (override)
        if profile != "default":
            profile_path = os.path.join(config_dir, f"{profile}.yaml")
            profile_data = self._load_yaml(profile_path)
            self._merge_dicts(self._data, profile_data)

        # 5. Override from environment variables (optional, for Docker/K8s)
        self._apply_env_overrides()

        # 4. Override from CLI arguments (HIGHEST PRIORITY)
        self._apply_cli_overrides()

        logger.info("Configuration loaded successfully.")

    def _apply_cli_overrides(self) -> None:
        """Reads CLI parameters that override the YAML/ENV configuration."""
        parser = argparse.ArgumentParser(add_help=False)
        # Register the CLI argument we care about
        parser.add_argument(
            "--collection-name", type=str, help="Overrides the Qdrant collection name (from YAML)"
        )

        ### Add a flag for the bucket
        parser.add_argument("--bucket", type=str, help="Overrides the S3 Bucket name")

        # We use parse_known_args to ignore the other flags provided by the user
        args, _ = parser.parse_known_args()

        if args.collection_name:
            logger.info(
                f"Detected CLI argument for collection. Overriding: vector_db.collection_name = '{args.collection_name}'"
            )
            # Make sure the branch in the dict exists
            if "vector_db" not in self._data:
                self._data["vector_db"] = {}

            # Override the value in the configuration dict
            self._data["vector_db"]["collection_name"] = args.collection_name

        ### Save the bucket from CLI, if provided
        if args.bucket:
            logger.info(f"Detected CLI argument for S3. Overriding: s3.bucket = '{args.bucket}'")
            if "s3" not in self._data:
                self._data["s3"] = {}
            self._data["s3"]["bucket"] = args.bucket

    def _load_yaml(self, path: str) -> dict[str, Any]:
        if not os.path.exists(path):
            logger.warning(f"Config file does not exist: {path}")
            return {}
        try:
            with open(path, encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            logger.error(f"YAML parsing error {path}: {e}")
            return {}

    def _merge_dicts(self, base: dict[str, Any], override: dict[str, Any]) -> None:
        """Recursively merge dictionaries."""
        for k, v in override.items():
            if isinstance(v, dict) and k in base and isinstance(base[k], dict):
                self._merge_dicts(base[k], v)
            else:
                base[k] = v

    def _apply_env_overrides(self) -> None:
        """
        Allows overriding any key via ENV.
        Convention: APP__SECTION__KEY (double underscore is the separator)
        """
        prefix = "APP__"
        for env_key, env_val in os.environ.items():
            if env_key.startswith(prefix):
                # Strip the prefix and split on __
                keys = env_key[len(prefix) :].lower().split("__")

                # Navigate deep into the dict
                target = self._data
                for k in keys[:-1]:
                    if k not in target:
                        target[k] = {}
                    target = target[k]

                # Set the value
                target[keys[-1]] = env_val
                logger.debug(f"Overridden from ENV: {keys} = {env_val}")

        ### Directly load S3_BUCKET from ENV (if present)
        s3_bucket_env = os.getenv("S3_BUCKET")
        if s3_bucket_env:
            if "s3" not in self._data:
                self._data["s3"] = {}
            self._data["s3"]["bucket"] = s3_bucket_env
            logger.info(
                f"Detected S3_BUCKET environment variable. Setting: s3.bucket = '{s3_bucket_env}'"
            )

    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Get a value from the configuration using dot notation.
        E.g. config.get("vector_db.collection_name")
        """
        keys = key_path.split(".")
        val = self._data
        for k in keys:
            if isinstance(val, dict) and k in val:
                val = val[k]
            else:
                return default
        return val


_settings: Config | None = None


def get_settings() -> Config:
    global _settings
    if _settings is None:
        _settings = Config()
    return _settings


def get_env(name: str, default: str | None = None) -> str | None:
    """Read an environment variable through the config layer.

    config_loader is the only sanctioned reader of ``os.environ`` (CLAUDE.md).
    Secrets (API keys, credentials) must come from the environment / deploy
    secret store at runtime — never from YAML config files or the repo.
    """
    return os.getenv(name, default)
