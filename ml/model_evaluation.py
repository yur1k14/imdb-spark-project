from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator, MulticlassClassificationEvaluator, RegressionEvaluator,
)
from pyspark.ml.regression import DecisionTreeRegressor
from pyspark.ml.tuning import CrossValidator
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

REGRESSION_METRICS = ["rmse", "r2"]
CLASSIFICATION_METRICS = ["accuracy", "precision_1", "recall_1", "f1_1", "auc_roc"]

CV_NUM_FOLDS = 3
CV_PARALLELISM = 2
CV_SEED = 42

DEPTH_CURVE_DEPTHS = [2, 4, 6, 8, 10, 12, 15, 20]


def _regression_evaluators(label_col):
    return {
        metric: RegressionEvaluator(labelCol=label_col, metricName=metric)
        for metric in REGRESSION_METRICS
    }


def _classification_evaluators(label_col):
    def by_label(metric_name):
        return MulticlassClassificationEvaluator(
            labelCol=label_col, metricName=metric_name, metricLabel=1.0
        )

    return {
        "accuracy": MulticlassClassificationEvaluator(labelCol=label_col, metricName="accuracy"),
        "precision_1": by_label("precisionByLabel"),
        "recall_1": by_label("recallByLabel"),
        "f1_1": by_label("fMeasureByLabel"),
        "auc_roc": BinaryClassificationEvaluator(
            labelCol=label_col, rawPredictionCol="rawPrediction", metricName="areaUnderROC"
        ),
    }


def _evaluate(models, data_df, evaluators):
    results = {}
    for name, model in models.items():
        predictions = model.transform(data_df).cache()
        results[name] = {metric: ev.evaluate(predictions) for metric, ev in evaluators.items()}
        predictions.unpersist()
    return results


def evaluate_regression_models(models, data_df, label_col):
    return _evaluate(models, data_df, _regression_evaluators(label_col))


def evaluate_classification_models(models, data_df, label_col):
    return _evaluate(models, data_df, _classification_evaluators(label_col))


def regression_cv_evaluator(label_col):
    return RegressionEvaluator(labelCol=label_col, metricName="rmse")


def classification_cv_evaluator(label_col):
    return BinaryClassificationEvaluator(
        labelCol=label_col, rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )


def _param_map_to_dict(param_map):
    return {param.name: value for param, value in param_map.items()}


def cross_validate_models(models, param_grids, evaluator, train_df):
    """Підбір гіперпараметрів через CrossValidator.

    Повертає (best_models, tuning_info), де tuning_info[name] містить метрику CV,
    найкращі параметри та avgMetrics для кожної комбінації сітки.
    """
    best_models, tuning_info = {}, {}
    for name, estimator in models.items():
        cv = CrossValidator(
            estimator=estimator,
            estimatorParamMaps=param_grids[name],
            evaluator=evaluator,
            numFolds=CV_NUM_FOLDS,
            parallelism=CV_PARALLELISM,
            seed=CV_SEED,
        )
        cv_model = cv.fit(train_df)
        param_maps = cv_model.getEstimatorParamMaps()
        avg_metrics = list(cv_model.avgMetrics)
        pick = max if evaluator.isLargerBetter() else min
        best_idx = pick(range(len(avg_metrics)), key=avg_metrics.__getitem__)

        best_models[name] = cv_model.bestModel
        tuning_info[name] = {
            "metric": evaluator.getMetricName(),
            "best_params": _param_map_to_dict(param_maps[best_idx]),
            "best_cv_metric": avg_metrics[best_idx],
            "grid": [(_param_map_to_dict(pm), m) for pm, m in zip(param_maps, avg_metrics)],
        }
    return best_models, tuning_info


def format_params(params):
    return ", ".join(f"{k}={v}" for k, v in params.items())


def print_cv_results(tuning_info, title):
    print(f"\n=== {title}: CrossValidator ({CV_NUM_FOLDS} folds) ===")
    for name, info in tuning_info.items():
        print(f"\n{name}  (CV metric: {info['metric']})")
        for params, metric in info["grid"]:
            marker = "  <- best" if params == info["best_params"] else ""
            print(f"    {format_params(params):<45} avg {info['metric']} = {metric:.4f}{marker}")
        print(f"  best params: {format_params(info['best_params'])}  "
              f"(avg {info['metric']} = {info['best_cv_metric']:.4f})")


def compute_depth_curve(task, train_df, test_df, label_col, depths=DEPTH_CURVE_DEPTHS):
    """Train/test метрика DecisionTree залежно від maxDepth (RMSE для регресії, accuracy для класифікації)."""
    if task == "regression":
        estimator_cls, metric = DecisionTreeRegressor, "rmse"
        evaluator = RegressionEvaluator(labelCol=label_col, metricName=metric)
    else:
        estimator_cls, metric = DecisionTreeClassifier, "accuracy"
        evaluator = MulticlassClassificationEvaluator(labelCol=label_col, metricName=metric)

    train_scores, test_scores = [], []
    for depth in depths:
        model = estimator_cls(featuresCol="features", labelCol=label_col, maxDepth=depth, seed=42).fit(train_df)
        train_scores.append(evaluator.evaluate(model.transform(train_df)))
        test_scores.append(evaluator.evaluate(model.transform(test_df)))
    return {"metric": metric, "depths": list(depths), "train": train_scores, "test": test_scores}


def print_comparison_table(results, title):

    print(f"\n=== {title} ===")
    metric_names = list(next(iter(results.values())).keys())
    print(f"{'Model':<25}" + "".join(f"{metric:>14}" for metric in metric_names))
    for name, metrics in results.items():
        print(f"{name:<25}" + "".join(f"{metrics[metric]:>14.4f}" for metric in metric_names))


METRICS_CSV_COLUMNS = REGRESSION_METRICS + CLASSIFICATION_METRICS


def save_metrics_csv(spark, path, task_results, task_tuning):
    """task_results: {task: {"train"/"test": {model: {metric: value}}}}, task_tuning: {task: tuning_info}."""
    schema = StructType(
        [StructField("model", StringType(), False),
         StructField("task", StringType(), False),
         StructField("split", StringType(), False)]
        + [StructField(m, DoubleType(), True) for m in METRICS_CSV_COLUMNS]
        + [StructField("cv_metric", StringType(), True),
           StructField("best_cv_score", DoubleType(), True),
           StructField("best_params", StringType(), True)]
    )
    rows = []
    for task, results in task_results.items():
        for split, by_model in results.items():
            for model_name, metrics in by_model.items():
                info = task_tuning[task][model_name]
                rows.append(
                    (model_name, task, split)
                    + tuple(float(metrics[m]) if m in metrics else None for m in METRICS_CSV_COLUMNS)
                    + (info["metric"], float(info["best_cv_metric"]), format_params(info["best_params"]))
                )
    df = spark.createDataFrame(rows, schema=schema)
    df.coalesce(1).write.mode("overwrite").option("header", True).csv(path)
    print(f"\nМетрики збережено в {path}")
    return df
