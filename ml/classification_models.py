from pyspark.ml.classification import DecisionTreeClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.tuning import ParamGridBuilder

from ml.model_evaluation import classification_cv_evaluator, cross_validate_models

CLASSIFICATION_LABEL_COL = "is_high_rated"


def get_classification_models():

    return {
        "LogisticRegression": LogisticRegression(
            featuresCol="features", labelCol=CLASSIFICATION_LABEL_COL
        ),
        "DecisionTreeClassifier": DecisionTreeClassifier(
            featuresCol="features", labelCol=CLASSIFICATION_LABEL_COL, seed=42
        ),
        "RandomForestClassifier": RandomForestClassifier(
            featuresCol="features", labelCol=CLASSIFICATION_LABEL_COL, seed=42
        ),
    }


def get_classification_param_grids(models):
    log, dt, rf = (models["LogisticRegression"], models["DecisionTreeClassifier"],
                   models["RandomForestClassifier"])
    return {
        "LogisticRegression": ParamGridBuilder()
        .addGrid(log.regParam, [0.0, 0.01, 0.1])
        .addGrid(log.elasticNetParam, [0.0, 0.5])
        .build(),
        "DecisionTreeClassifier": ParamGridBuilder()
        .addGrid(dt.maxDepth, [5, 10, 15])
        .build(),
        "RandomForestClassifier": ParamGridBuilder()
        .addGrid(rf.numTrees, [20, 50])
        .addGrid(rf.maxDepth, [5, 10])
        .build(),
    }


def train_classification_models(train_df):
    """Повертає (best_models, tuning_info) після CrossValidator по кожній моделі."""
    models = get_classification_models()
    return cross_validate_models(
        models, get_classification_param_grids(models),
        classification_cv_evaluator(CLASSIFICATION_LABEL_COL), train_df,
    )
