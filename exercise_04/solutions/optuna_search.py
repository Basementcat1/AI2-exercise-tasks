"""
Exercise 04 - Hyperparameter Optimization with Optuna (SOLUTION)
=================================================================
Reference:
    https://github.com/optuna/optuna-examples/blob/main/pytorch/pytorch_simple.py
"""

import os
import sys
import copy
import argparse

import yaml
import optuna
import matplotlib
matplotlib.use("Agg")  # headless backend for SLURM nodes
import matplotlib.pyplot as plt
from optuna.visualization.matplotlib import (
    plot_optimization_history,
    plot_param_importances,
    plot_parallel_coordinate,
)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from train import train_and_evaluate


def load_config(config_path):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def objective(trial, base_config):
    config = copy.deepcopy(base_config)

    # Suggest hyperparameters
    lr = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
    dropout = trial.suggest_float("dropout", 0.2, 0.7)
    batch_size = trial.suggest_categorical("batch_size", [8, 16, 32, 64])

    # Update config
    config["training"]["learning_rate"] = lr
    config["model"]["dropout"] = dropout
    config["data"]["batch_size"] = batch_size

    print(f"\nTrial {trial.number}: lr={lr:.6f}, dropout={dropout:.3f}, "
          f"batch_size={batch_size}")

    # Train and return validation accuracy
    val_accuracy = train_and_evaluate(config)

    return val_accuracy


def main(config_path):
    base_config = load_config(config_path)
    print(f"Loaded base config from: {config_path}")
    print(f"Starting Optuna hyperparameter search...")

    # Create study
    study = optuna.create_study(
        direction="maximize",
        study_name=base_config["experiment_name"],
    )

    # Run optimization
    study.optimize(
        lambda trial: objective(trial, base_config),
        n_trials=base_config["training"]["n_trials"],
    )

    # --- Print results ---
    print("\n" + "=" * 60)
    print("OPTIMIZATION COMPLETE")
    print("=" * 60)

    print(f"\nNumber of finished trials: {len(study.trials)}")

    best_trial = study.best_trial
    print(f"\nBest trial:")
    print(f"  Value (val accuracy): {best_trial.value:.4f}")
    print(f"  Params:")
    for key, value in best_trial.params.items():
        print(f"    {key}: {value}")

    # --- Print all trials summary ---
    print("\nAll trials:")
    for t in study.trials:
        print(f"  Trial {t.number}: val_acc={t.value:.4f} | params={t.params}")

    # --- Visualization ---
    os.makedirs("outputs/optuna", exist_ok=True)

    ax = plot_optimization_history(study)
    ax.figure.savefig("outputs/optuna/optimization_history.png", bbox_inches="tight")
    plt.close(ax.figure)

    ax = plot_param_importances(study)
    ax.figure.savefig("outputs/optuna/param_importances.png", bbox_inches="tight")
    plt.close(ax.figure)

    ax = plot_parallel_coordinate(study)
    ax.figure.savefig("outputs/optuna/param_relationships.png", bbox_inches="tight")
    plt.close(ax.figure)

    print("\nVisualization plots saved to outputs/optuna/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optuna hyperparameter search")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to base config YAML file")
    args = parser.parse_args()

    main(args.config)
