"""Runs Module 3A: trains and evaluates the Random Forest and SVM baselines."""
import argparse
import logging
import sys

from src import config
from src.baseline_models import print_results, train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Module 3A: baseline classifiers")
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()

    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(config.LOGS_DIR / "module3_baselines.log", encoding="utf-8"),
        ],
    )

    results = train_and_evaluate(cv_folds=args.cv_folds)
    print_results(results)
    print(f"\nModels saved in : {config.MODELS_DIR}")
    print(f"Metrics + plots : {config.RESULTS_DIR}")
    print("Module 3A complete.")


if __name__ == "__main__":
    main()