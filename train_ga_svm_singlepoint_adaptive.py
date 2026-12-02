#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import random
import sys
from typing import Any, Dict

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from dataset_utils import load_dataset, split_dataset
from models.ga_svm_singlepoint_adaptive import SinglePointAdaptiveGeneticSVMPredictor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train GA-SVM with single-point crossover and adaptive mutation"
    )
    parser.add_argument("--data", default=os.path.join("dataset", "industrial_dataset.csv"))
    parser.add_argument("--target", default="Target")
    parser.add_argument("--dataset-dir", default="dataset")
    parser.add_argument("--output-dir", default="output-ga-svm-singlepoint-adaptive")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--population", type=int, default=30)
    parser.add_argument("--generations", type=int, default=50)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--tournament-size", type=int, default=3)
    parser.add_argument("--mutation-rate", type=float, default=0.08)
    parser.add_argument("--min-mutation-rate", type=float, default=0.02)
    parser.add_argument("--max-mutation-rate", type=float, default=0.20)
    parser.add_argument("--stagnation-limit", type=int, default=5)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not 0.05 <= args.test_size < 0.95:
        raise ValueError("--test-size must be between 0.05 and 0.95")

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

    model = SinglePointAdaptiveGeneticSVMPredictor(
        population_size=args.population,
        generations=args.generations,
        cv_folds=args.cv_folds,
        random_seed=args.seed,
        tournament_size=args.tournament_size,
        mutation_rate=args.mutation_rate,
        min_mutation_rate=args.min_mutation_rate,
        max_mutation_rate=args.max_mutation_rate,
        stagnation_limit=args.stagnation_limit
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    metrics: Dict[str, float] = {
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "R2": float(r2_score(y_test, predictions))
    }

    os.makedirs(args.output_dir, exist_ok=True)
    fitness_plot_path = os.path.join(
        args.output_dir, "ga_singlepoint_adaptive_iteration_history.png"
    )
    mutation_plot_path = os.path.join(
        args.output_dir, "ga_singlepoint_adaptive_mutation_rate.png"
    )
    model.plot_fitness_history(fitness_plot_path)
    model.plot_mutation_rate_history(mutation_plot_path)
    joblib.dump(
        model,
        os.path.join(args.output_dir, "ga_svm_singlepoint_adaptive_model.joblib")
    )
    results: Dict[str, Any] = {
        "model_type": "ga-svm-singlepoint-adaptive",
        "dataset": os.path.abspath(args.data),
        "random_seed": args.seed,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "metrics": metrics,
        "model_details": model.details()
    }
    results_path = os.path.join(
        args.output_dir, "ga_svm_singlepoint_adaptive_results.json"
    )
    with open(results_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)

    print("Test metrics: MAE={:.6f}, RMSE={:.6f}, R2={:.6f}".format(
        metrics["MAE"], metrics["RMSE"], metrics["R2"]))
    print("Saved single-point/adaptive GA-SVM results to {}".format(
        os.path.abspath(args.output_dir)))
    print("Saved fitness history plot to {}".format(os.path.abspath(fitness_plot_path)))
    print("Saved mutation-rate plot to {}".format(os.path.abspath(mutation_plot_path)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
