from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .ga_svm import GeneticSVMPredictor


class AdaptiveGeneticSVMPredictor(GeneticSVMPredictor):
    """GA-SVM feature selector using uniform crossover and adaptive bit flips."""

    def __init__(self, population_size: int = 20, generations: int = 30,
                 cv_folds: int = 3, random_seed: int = 42,
                 tournament_size: int = 3, C: float = 1.0,
                 epsilon: float = 0.1, gamma: str = "scale",
                 mutation_rate: float = 0.08, min_mutation_rate: float = 0.02,
                 max_mutation_rate: float = 0.20, stagnation_limit: int = 5,
                 increase_factor: float = 1.5,
                 decrease_factor: float = 0.9) -> None:
        super(AdaptiveGeneticSVMPredictor, self).__init__(
            population_size=population_size,
            generations=generations,
            cv_folds=cv_folds,
            random_seed=random_seed,
            tournament_size=tournament_size,
            C=C,
            epsilon=epsilon,
            gamma=gamma
        )
        if not 0 < min_mutation_rate <= mutation_rate <= max_mutation_rate <= 1:
            raise ValueError(
                "Mutation rates must satisfy 0 < min <= initial <= max <= 1"
            )
        if stagnation_limit < 1:
            raise ValueError("stagnation_limit must be at least 1")
        if increase_factor <= 1:
            raise ValueError("increase_factor must be greater than 1")
        if not 0 < decrease_factor < 1:
            raise ValueError("decrease_factor must be between 0 and 1")

        self.initial_mutation_rate = mutation_rate
        self.min_mutation_rate = min_mutation_rate
        self.max_mutation_rate = max_mutation_rate
        self.stagnation_limit = stagnation_limit
        self.increase_factor = increase_factor
        self.decrease_factor = decrease_factor
        self.mutation_rate = mutation_rate
        self.mutation_rate_history: List[float] = []
        self.best_fitness_history: List[float] = []
        self.best_feature_count_history: List[int] = []
        self._best_fitness = float("inf")
        self._stagnant_generations = 0

    def _crossover(self, parent_a: np.ndarray,
                   parent_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        inherit_from_b = np.random.random(size=len(parent_a)) < 0.5
        child_a = np.where(inherit_from_b, parent_b, parent_a)
        child_b = np.where(inherit_from_b, parent_a, parent_b)
        return child_a.astype(np.int8), child_b.astype(np.int8)

    def _mutate(self, chromosome: np.ndarray,
                mutation_rate: Optional[float] = None) -> np.ndarray:
        rate = self.mutation_rate if mutation_rate is None else mutation_rate
        mutated = chromosome.copy()
        flip_mask = np.random.random(size=len(mutated)) < rate
        mutated[flip_mask] = 1 - mutated[flip_mask]
        if mutated.sum() == 0:
            mutated[np.random.randint(0, len(mutated))] = 1
        return mutated.astype(np.int8)

    def _record_generation(self, generation: int, population: List[np.ndarray],
                           fitness: List[float]) -> None:
        super(AdaptiveGeneticSVMPredictor, self)._record_generation(
            generation, population, fitness
        )
        best_index = int(np.argmin(fitness))
        generation_best = float(fitness[best_index])
        self.best_fitness_history.append(generation_best)
        self.best_feature_count_history.append(
            int(self._selected_mask(population[best_index]).sum())
        )
        self.mutation_rate_history.append(self.mutation_rate)

        if generation_best < self._best_fitness - 1e-12:
            self._best_fitness = generation_best
            self._stagnant_generations = 0
            if generation > 0:
                self.mutation_rate = max(
                    self.min_mutation_rate,
                    self.mutation_rate * self.decrease_factor
                )
        elif generation > 0:
            self._stagnant_generations += 1
            if self._stagnant_generations >= self.stagnation_limit:
                self.mutation_rate = min(
                    self.max_mutation_rate,
                    self.mutation_rate * self.increase_factor
                )
                self._stagnant_generations = 0

    def fit(self, X: pd.DataFrame,
            y: pd.Series) -> "AdaptiveGeneticSVMPredictor":
        self.mutation_rate = self.initial_mutation_rate
        self.mutation_rate_history = []
        self.best_fitness_history = []
        self.best_feature_count_history = []
        self._best_fitness = float("inf")
        self._stagnant_generations = 0
        super(AdaptiveGeneticSVMPredictor, self).fit(X, y)

        self._details.update({
            "crossover": "uniform",
            "mutation": "adaptive_bit_flip",
            "initial_mutation_rate": self.initial_mutation_rate,
            "final_mutation_rate": self.mutation_rate,
            "min_mutation_rate": self.min_mutation_rate,
            "max_mutation_rate": self.max_mutation_rate,
            "stagnation_limit": self.stagnation_limit,
            "increase_factor": self.increase_factor,
            "decrease_factor": self.decrease_factor,
            "iteration_history": {
                "generation": list(self.fitness_history["generation"]),
                "best_fitness": list(self.best_fitness_history),
                "mutation_rate": list(self.mutation_rate_history),
                "feature_count": list(self.best_feature_count_history)
            }
        })
        return self

    def plot_fitness_history(self, output_path: str) -> None:
        if not self.best_fitness_history:
            raise RuntimeError("No iteration history has been recorded")

        import matplotlib.pyplot as plt

        generations = self.fitness_history["generation"]
        figure, fitness_axis = plt.subplots(figsize=(10, 6))
        mutation_axis = fitness_axis.twinx()
        feature_axis = fitness_axis.twinx()
        feature_axis.spines["right"].set_position(("outward", 55))

        fitness_line, = fitness_axis.plot(
            generations,
            self.best_fitness_history,
            color="tab:blue",
            marker="o",
            label="Best MSE"
        )
        mutation_line, = mutation_axis.plot(
            generations,
            self.mutation_rate_history,
            color="tab:orange",
            marker="s",
            label="Mutation rate"
        )
        feature_line, = feature_axis.plot(
            generations,
            self.best_feature_count_history,
            color="tab:green",
            marker="^",
            label="Selected feature count"
        )

        fitness_axis.set_xlabel("Generation")
        fitness_axis.set_ylabel("Best MSE", color="tab:blue")
        mutation_axis.set_ylabel("Mutation rate", color="tab:orange")
        feature_axis.set_ylabel("Selected feature count", color="tab:green")
        fitness_axis.set_title("Adaptive GA-SVM Iteration History")
        fitness_axis.grid(True, linestyle="--", alpha=0.5)

        lines = [fitness_line, mutation_line, feature_line]
        fitness_axis.legend(lines, [line.get_label() for line in lines], loc="best")
        figure.tight_layout()
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(figure)
