from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .ga_svm import GeneticSVMPredictor


class UniformFixedMutationGeneticSVMPredictor(GeneticSVMPredictor):
    """GA-SVM feature selector with uniform crossover and fixed bit-flip rate."""

    def __init__(self, population_size: int = 20, generations: int = 30,
                 cv_folds: int = 3, random_seed: int = 42,
                 tournament_size: int = 3, C: float = 1.0,
                 epsilon: float = 0.1, gamma: str = "scale",
                 mutation_rate: float = 0.08) -> None:
        super(UniformFixedMutationGeneticSVMPredictor, self).__init__(
            population_size=population_size,
            generations=generations,
            cv_folds=cv_folds,
            random_seed=random_seed,
            tournament_size=tournament_size,
            C=C,
            epsilon=epsilon,
            gamma=gamma
        )
        if not 0.0 <= mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be between 0 and 1")
        self.mutation_rate = mutation_rate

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

    def fit(self, X: pd.DataFrame,
            y: pd.Series) -> "UniformFixedMutationGeneticSVMPredictor":
        super(UniformFixedMutationGeneticSVMPredictor, self).fit(X, y)
        self._details.update({
            "crossover": "uniform",
            "mutation": "fixed_bit_flip",
            "mutation_rate": self.mutation_rate
        })
        return self
