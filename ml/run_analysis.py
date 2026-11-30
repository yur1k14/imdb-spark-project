from extract import spark

from ml.classification_models import CLASSIFICATION_LABEL_COL, train_classification_models
from ml.feature_engineering import prepare_train_test_data
from ml.model_evaluation import evaluate_classification_models, evaluate_regression_models, print_comparison_table
from ml.regression_models import REGRESSION_LABEL_COL, train_regression_models


def run():
    spark.sparkContext.setLogLevel("WARN")

    train_df, test_df = prepare_train_test_data()
    train_df.cache()
    test_df.cache()

    print("=== REGRESSION: predicting averageRating ===")
    regression_models = train_regression_models(train_df)
    print_comparison_table(
        evaluate_regression_models(regression_models, train_df, REGRESSION_LABEL_COL),
        "Regression - train set"
    )
    print_comparison_table(
        evaluate_regression_models(regression_models, test_df, REGRESSION_LABEL_COL),
        "Regression - test set"
    )

    print("\n=== CLASSIFICATION: predicting is_high_rated (averageRating >= 7.0) ===")
    classification_models = train_classification_models(train_df)
    print_comparison_table(
        evaluate_classification_models(classification_models, train_df, CLASSIFICATION_LABEL_COL),
        "Classification - train set"
    )
    print_comparison_table(
        evaluate_classification_models(classification_models, test_df, CLASSIFICATION_LABEL_COL),
        "Classification - test set"
    )


if __name__ == "__main__":
    run()
