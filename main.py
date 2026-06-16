from src.data import load_balanced_mnist, standardize_data
from src.experiment import run_main_experiment, run_hyperparameter_experiment


def main():
    X, y = load_balanced_mnist()

    print("Standardizing data...")
    X_scaled = standardize_data(X)

    print("Running main experiment...")
    main_results = run_main_experiment(X_scaled, y)

    print("\nMain results:")
    print(main_results)

    print("\nRunning hyperparameter experiment...")
    hyperparameter_results = run_hyperparameter_experiment(X_scaled, y)

    print("\nHyperparameter results:")
    print(hyperparameter_results)


if __name__ == "__main__":
    main()