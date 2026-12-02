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
