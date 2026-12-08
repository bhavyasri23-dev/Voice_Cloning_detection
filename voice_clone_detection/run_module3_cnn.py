"""Runs Module 3B: trains and evaluates the CNN on log-mel spectrograms."""
import argparse
import logging
import sys

from src import config
from src.train_cnn import print_results, train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Module 3B: CNN training")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    args = parser.parse_args()

    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(config.LOGS_DIR / "module3_cnn.log", encoding="utf-8"),
        ],
    )

    results = train_and_evaluate(
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        patience=args.patience, seed=args.seed,
    )
    print_results(results)
    print(f"\nBest checkpoint : {config.MODELS_DIR / 'cnn_best.pt'}")
    print(f"Metrics + plots : {config.RESULTS_DIR}")
    print("Module 3B complete.")


if __name__ == "__main__":
    main()