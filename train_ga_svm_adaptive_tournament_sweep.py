#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import json
import os
import random
import sys
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from dataset_utils import load_dataset, split_dataset
from models.ga_svm_adaptive import AdaptiveGeneticSVMPredictor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate adaptive GA-SVM over tournament sizes 2 to 10"
    )
    parser.add_argument("--data", default=os.path.join("dataset", "industrial_dataset.csv"))
    parser.add_argument("--target", default="Target")
    parser.add_argument("--dataset-dir", default="dataset")
    parser.add_argument("--output-dir", default="output-ga-svm-adaptive-tournament-sweep")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--population", type=int, default=30)
    parser.add_argument("--generations", type=int, default=50)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--mutation-rate", type=float, default=0.08)
    parser.add_argument("--min-mutation-rate", type=float, default=0.02)
    parser.add_argument("--max-mutation-rate", type=float, default=0.20)
    parser.add_argument("--stagnation-limit", type=int, default=5)
    return parser


def plot_results(results: List[Dict[str, Any]], output_path: str) -> None:
    import matplotlib.pyplot as plt

    tournament_sizes = [int(result["tournament_size"]) for result in results]
    cv_rmse = [float(result["cv_rmse"]) for result in results]
    test_rmse = [float(result["test_rmse"]) for result in results]

    plt.figure(figsize=(9, 6))
    plt.plot(tournament_sizes, cv_rmse, marker="o", label="Best CV RMSE")
    plt.plot(tournament_sizes, test_rmse, marker="s", label="Test RMSE")
    plt.xlabel("Tournament size")
    plt.ylabel("RMSE")
    plt.title("Adaptive GA-SVM Performance by Tournament Size")
    plt.xticks(tournament_sizes)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> int:
    args = build_parser().parse_args()
    if not 0.05 <= args.test_size < 0.95:
        raise ValueError("--test-size must be between 0.05 and 0.95")
    if args.population < 10:
        raise ValueError("--population must be at least 10 for tournament sizes 2-10")
    if args.generations <= 0:
        raise ValueError("--generations must be positive")
    if args.cv_folds < 2:
        raise ValueError("--cv-folds must be at least 2")

    np.random.seed(args.seed)
    random.seed(args.seed)
    features, target = load_dataset(args.data, args.target)
    X_train, X_test, y_train, y_test = split_dataset(
        features,
        target,
        dataset_dir=args.dataset_dir,
        test_size=args.test_size,
        random_seed=args.seed
    )

    results: List[Dict[str, Any]] = []
    for tournament_size in range(2, 11):
        print(
            "Training with tournament size {}/10 "
            "(population={}, generations={})".format(
                tournament_size, args.population, args.generations
            ),
            flush=True
        )
        model = AdaptiveGeneticSVMPredictor(
            population_size=args.population,
            generations=args.generations,
            cv_folds=args.cv_folds,
            random_seed=args.seed,
            tournament_size=tournament_size,
            mutation_rate=args.mutation_rate,
            min_mutation_rate=args.min_mutation_rate,
            max_mutation_rate=args.max_mutation_rate,
            stagnation_limit=args.stagnation_limit
        )
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        details = model.details()
        results.append({
            "tournament_size": tournament_size,
            "cv_mse": float(details["cv_mse"]),
            "cv_rmse": float(details["cv_rmse"]),
            "test_mae": float(mean_absolute_error(y_test, predictions)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "test_r2": float(r2_score(y_test, predictions)),
            "feature_count": int(details["feature_count"]),
            "selected_features": details["selected_features"],
            "final_mutation_rate": float(details["final_mutation_rate"])
        })

    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, "tournament_sweep_results.csv")
    json_path = os.path.join(args.output_dir, "tournament_sweep_results.json")
    plot_path = os.path.join(args.output_dir, "tournament_sweep_rmse.png")
    fieldnames = [
        "tournament_size",
        "cv_mse",
        "cv_rmse",
        "test_mae",
        "test_rmse",
        "test_r2",
        "feature_count",
        "selected_features",
        "final_mutation_rate"
    ]

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            row = dict(result)
            row["selected_features"] = json.dumps(
                row["selected_features"], ensure_ascii=False
            )
            writer.writerow(row)

    summary = {
        "model_type": "ga-svm-adaptive-tournament-sweep",
        "dataset": os.path.abspath(args.data),
        "random_seed": args.seed,
        "test_size": args.test_size,
        "population_size": args.population,
        "generations": args.generations,
        "cv_folds": args.cv_folds,
        "tournament_sizes": list(range(2, 11)),
        "results": results
    }
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    plot_results(results, plot_path)
    print("Saved tournament sweep results to {}".format(os.path.abspath(args.output_dir)))
    print("CSV: {}".format(os.path.abspath(csv_path)))
    print("JSON: {}".format(os.path.abspath(json_path)))
    print("Plot: {}".format(os.path.abspath(plot_path)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
