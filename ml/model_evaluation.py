from pyspark.ml.evaluation import MulticlassClassificationEvaluator, RegressionEvaluator

REGRESSION_METRICS = ["rmse", "r2"]
CLASSIFICATION_METRICS = ["accuracy", "weightedPrecision", "weightedRecall", "f1"]


def evaluate_regression_models(models, data_df, label_col):
    results = {}
    for name, model in models.items():
        predictions = model.transform(data_df)
        results[name] = {
            metric: RegressionEvaluator(labelCol=label_col, metricName=metric).evaluate(predictions)
            for metric in REGRESSION_METRICS
        }
    return results


def evaluate_classification_models(models, data_df, label_col):

    results = {}
    for name, model in models.items():
        predictions = model.transform(data_df)
        results[name] = {
            metric: MulticlassClassificationEvaluator(labelCol=label_col, metricName=metric).evaluate(predictions)
            for metric in CLASSIFICATION_METRICS
        }
    return results


def print_comparison_table(results, title):

    print(f"\n=== {title} ===")
    metric_names = list(next(iter(results.values())).keys())
    print(f"{'Model':<25}" + "".join(f"{metric:>18}" for metric in metric_names))
    for name, metrics in results.items():
        print(f"{name:<25}" + "".join(f"{metrics[metric]:>18.4f}" for metric in metric_names))
