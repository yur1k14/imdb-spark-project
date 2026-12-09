import os

from extract import spark

from ml.classification_models import CLASSIFICATION_LABEL_COL, train_classification_models
from ml.feature_engineering import prepare_train_test_data
from ml.model_evaluation import (
    compute_depth_curve, evaluate_classification_models, evaluate_regression_models,
    print_comparison_table, print_cv_results, save_metrics_csv,
)
from ml.regression_models import REGRESSION_LABEL_COL, train_regression_models
from ml.visualization import generate_all_plots

METRICS_CSV_PATH = os.path.join("results", "ml_metrics.csv")


def print_dataset_statistics(train_df, test_df, label_col):
    n_train, n_test = train_df.count(), test_df.count()
    total = n_train + n_test
    print("\n=== Статистика модельного датасету ===")
    print(f"Рядків після фільтрації: {total:,}")
    print(f"Train: {n_train:,} ({n_train / total:.1%})   Test: {n_test:,} ({n_test / total:.1%})")

    counts = {
        row[label_col]: row["count"]
        for row in train_df.select(label_col).union(test_df.select(label_col)).groupBy(label_col).count().collect()
    }
    print(f"Баланс класів {label_col}:")
    for label in (0, 1):
        n = counts.get(label, 0)
        print(f"  клас {label}: {n:,} ({n / total:.1%})")


def run():
    spark.sparkContext.setLogLevel("WARN")

    train_df, test_df = prepare_train_test_data()
    train_df.cache()
    test_df.cache()
    print_dataset_statistics(train_df, test_df, CLASSIFICATION_LABEL_COL)

    print("\n=== REGRESSION: predicting averageRating ===")
    regression_models, regression_tuning = train_regression_models(train_df)
    print_cv_results(regression_tuning, "Regression")
    regression_results = {
        "train": evaluate_regression_models(regression_models, train_df, REGRESSION_LABEL_COL),
        "test": evaluate_regression_models(regression_models, test_df, REGRESSION_LABEL_COL),
    }
    print_comparison_table(regression_results["train"], "Regression - train set")
    print_comparison_table(regression_results["test"], "Regression - test set")

    print("\n=== CLASSIFICATION: predicting is_high_rated (averageRating >= 7.0) ===")
    classification_models, classification_tuning = train_classification_models(train_df)
    print_cv_results(classification_tuning, "Classification")
    classification_results = {
        "train": evaluate_classification_models(classification_models, train_df, CLASSIFICATION_LABEL_COL),
        "test": evaluate_classification_models(classification_models, test_df, CLASSIFICATION_LABEL_COL),
    }
    print_comparison_table(classification_results["train"], "Classification - train set")
    print_comparison_table(classification_results["test"], "Classification - test set")

    save_metrics_csv(
        spark, METRICS_CSV_PATH,
        {"regression": regression_results, "classification": classification_results},
        {"regression": regression_tuning, "classification": classification_tuning},
    )

    print("\n=== DecisionTree: train/test метрика vs maxDepth ===")
    depth_curves = {
        "regression": compute_depth_curve("regression", train_df, test_df, REGRESSION_LABEL_COL),
        "classification": compute_depth_curve("classification", train_df, test_df, CLASSIFICATION_LABEL_COL),
    }
    for task, curve in depth_curves.items():
        print(f"{task} ({curve['metric']}):")
        for depth, tr, te in zip(curve["depths"], curve["train"], curve["test"]):
            print(f"  maxDepth={depth:<3} train={tr:.4f}  test={te:.4f}")

    generate_all_plots(
        train_df, test_df,
        regression_models, classification_models,
        regression_results, classification_results,
        REGRESSION_LABEL_COL, CLASSIFICATION_LABEL_COL,
        depth_curves,
    )


if __name__ == "__main__":
    run()
