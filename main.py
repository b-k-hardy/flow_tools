import argparse
import datetime as dt
from pathlib import Path

from ruamel.yaml import YAML


def load_config(path):
    with Path.open(path) as f:
        yaml = YAML(typ="safe")
        return yaml.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    # NOTE: add CLI flag to override config?
    args = parser.parse_args()

    config = load_config(args.config)
    name = config["data"]["name"]

    # Create timestamped output dir
    timestamp = dt.datetime.now(tz=dt.UTC).strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = Path("results") / name / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    # Copy config to output dir
    # shutil.copy2(args.config, output_dir / "config.yaml")

    # Run analysis
    # run_analysis(config, output_dir)


if __name__ == "__main__":
    main()
