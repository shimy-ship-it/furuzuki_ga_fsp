# Industrial CSV Prediction

All source and split CSV files are stored in `dataset/`. Data is randomly split into an 80% training set and a 20% test set.

## Structure

```text
train_ga_svm.py        Independent GA-SVM training entry point
train_ga_svm_adaptive.py Adaptive GA-SVM training entry point
train_neural.py        Independent PyTorch neural-network entry point
train_linear.py        Independent linear-regression entry point
dataset_utils.py       Dataset loading and 80/20 splitting
models/ga_svm.py      GA-SVM implementation
models/neural_network.py  PyTorch implementation
models/linear_regression.py Linear regression implementation
```

The models use separate implementations and separate training scripts. The neural network is implemented with a simple PyTorch feed-forward network, Adam, mini-batches, and CPU tensor operations without a validation split or early stopping.

## Install

```powershell
python -m pip install -r requirements.txt
```

## Train separately

```powershell
python train_ga_svm.py
python train_ga_svm_adaptive.py
python train_ga_svm_adaptive_population_sweep.py
python train_ga_svm_adaptive_tournament_sweep.py
python train_neural.py
python train_linear.py
```

### GA-SVM options

```text
--population       GA population size (default: 10)
--generations      GA generations (default: 5)
--cv-folds         Fitness cross-validation folds (default: 3)
--dataset-dir      Split CSV directory (default: dataset)
--output-dir       Output directory (default: output-ga-svm)
```

The GA minimizes positive cross-validation MSE; lower fitness values are better.

The adaptive GA-SVM variant keeps the baseline GA-SVM model unchanged, uses uniform crossover,
and adjusts its bit-flip mutation rate based on improvement or stagnation. Its defaults are
an initial rate of `0.08`, bounds of `0.02` to `0.20`, and a stagnation limit of 5 generations.
Run it with `python train_ga_svm_adaptive.py`; its outputs are saved under
`output-ga-svm-adaptive/`. Its three-metric iteration chart is saved as
`ga_adaptive_iteration_history.png`, separate from the baseline GA chart.

To compare population sizes from 10 to 100 in steps of 10, run
`python train_ga_svm_adaptive_population_sweep.py`. It writes CSV/JSON metrics and
an RMSE comparison plot to `output-ga-svm-adaptive-sweep/`. Use `--generations`
and `--cv-folds` to control runtime and evaluation settings.

To compare tournament sizes 2 through 10 with population 30 and 50 generations, run
`python train_ga_svm_adaptive_tournament_sweep.py`. It saves CSV/JSON metrics and
an RMSE plot under `output-ga-svm-adaptive-tournament-sweep/`. The population and
generation counts can be overridden for shorter test runs.

### Linear regression options

```text
--no-fit-intercept  Train without an intercept term
--dataset-dir       Split CSV directory (default: dataset)
--output-dir        Output directory (default: output-linear)
```

### PyTorch neural-network options

```text
--hidden-layers    Comma-separated hidden sizes (default: 64,32)
--activation       relu, tanh, or logistic (default: relu)
--max-iter         Training epoch limit (default: 500)
--batch-size       Mini-batch size (default: 64)
--learning-rate    Adam learning rate (default: 0.001)
--dataset-dir      Split CSV directory (default: dataset)
--output-dir       Output directory (default: output-neural)
```

Both scripts accept `--data`, `--target`, `--seed`, and `--test-size`. The split is saved as `dataset/train.csv` and `dataset/test.csv`.
