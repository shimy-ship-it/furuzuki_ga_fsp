from typing import Tuple

import numpy as np
import pandas as pd

from .ga_svm_adaptive import AdaptiveGeneticSVMPredictor


class SinglePointAdaptiveGeneticSVMPredictor(AdaptiveGeneticSVMPredictor):
    """GA-SVM feature selector with single-point crossover and adaptive mutation."""

    def _crossover(self, parent_a: np.ndarray,
                   parent_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if len(parent_a) < 2:
            return parent_a.copy(), parent_b.copy()
        point = np.random.randint(1, len(parent_a))
        child_a = np.concatenate([parent_a[:point], parent_b[point:]])
        child_b = np.concatenate([parent_b[:point], parent_a[point:]])
        return child_a.astype(np.int8), child_b.astype(np.int8)

    def fit(self, X: pd.DataFrame,
            y: pd.Series) -> "SinglePointAdaptiveGeneticSVMPredictor":
        super(SinglePointAdaptiveGeneticSVMPredictor, self).fit(X, y)
        self._details["crossover"] = "single_point"
        self._details["mutation"] = "adaptive_bit_flip"
        return self

    def plot_fitness_history(self, output_path: str) -> None:
        if not self.fitness_history["generation"]:
            raise RuntimeError("No fitness history has been recorded")

        import matplotlib.pyplot as plt

        generations = self.fitness_history["generation"]
        plt.figure(figsize=(8, 5))
        plt.plot(
            generations,
            self.fitness_history["max"],
            marker="o",
            label="Maximum MSE"
        )
        plt.plot(
            generations,
            self.fitness_history["min"],
            marker="o",
            label="Minimum MSE"
        )
        plt.plot(
            generations,
            self.fitness_history["mean"],
            marker="o",
            label="Average MSE"
        )
        plt.xlabel("Generation")
        plt.ylabel("MSE")
        plt.title("GA Positive MSE by Generation")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()

    def plot_mutation_rate_history(self, output_path: str) -> None:
        if not self.mutation_rate_history or not self.best_fitness_history:
            raise RuntimeError("No iteration history has been recorded")

        import matplotlib.pyplot as plt

        generations = self.fitness_history["generation"]
        figure, mutation_axis = plt.subplots(figsize=(10, 6))
        fitness_axis = mutation_axis.twinx()
        feature_axis = mutation_axis.twinx()
        feature_axis.spines["right"].set_position(("outward", 55))

        mutation_line, = mutation_axis.plot(
            generations,
            self.mutation_rate_history,
            color="tab:orange",
            marker="s",
            label="Mutation rate"
        )
        fitness_line, = fitness_axis.plot(
            generations,
            self.best_fitness_history,
            color="tab:blue",
            marker="o",
            label="Best fitness (MSE)"
        )
        feature_line, = feature_axis.plot(
            generations,
            self.best_feature_count_history,
            color="tab:green",
            marker="^",
            label="Selected feature count"
        )

        mutation_axis.set_xlabel("Generation")
        mutation_axis.set_ylabel("Mutation rate", color="tab:orange")
        fitness_axis.set_ylabel("Best fitness (MSE)", color="tab:blue")
        feature_axis.set_ylabel("Selected feature count", color="tab:green")
        mutation_axis.set_title("Adaptive Mutation, Fitness, and Feature Count")
        mutation_axis.grid(True, linestyle="--", alpha=0.5)

        lines = [mutation_line, fitness_line, feature_line]
        mutation_axis.legend(lines, [line.get_label() for line in lines], loc="best")
        figure.tight_layout()
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(figure)
