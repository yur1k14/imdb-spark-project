from pyspark.ml.regression import DecisionTreeRegressor, LinearRegression, RandomForestRegressor
from pyspark.ml.tuning import ParamGridBuilder

from ml.model_evaluation import cross_validate_models, regression_cv_evaluator

REGRESSION_LABEL_COL = "averageRating"


def get_regression_models():

    return {
        # solver="l-bfgs": з "auto" при elasticNetParam=0 Spark розв'язує нормальні рівняння,
        # і objectiveHistory не містить кривої збіжності.
        "LinearRegression": LinearRegression(
            featuresCol="features", labelCol=REGRESSION_LABEL_COL, solver="l-bfgs"
        ),
        "DecisionTreeRegressor": DecisionTreeRegressor(
            featuresCol="features", labelCol=REGRESSION_LABEL_COL, seed=42
        ),
        "RandomForestRegressor": RandomForestRegressor(
            featuresCol="features", labelCol=REGRESSION_LABEL_COL, seed=42
        ),
    }


def get_regression_param_grids(models):
    lin, dt, rf = (models["LinearRegression"], models["DecisionTreeRegressor"],
                   models["RandomForestRegressor"])
    return {
        "LinearRegression": ParamGridBuilder()
        .addGrid(lin.regParam, [0.0, 0.01, 0.1])
        .addGrid(lin.elasticNetParam, [0.0, 0.5])
        .build(),
        "DecisionTreeRegressor": ParamGridBuilder()
        .addGrid(dt.maxDepth, [5, 10, 15])
        .build(),
        "RandomForestRegressor": ParamGridBuilder()
        .addGrid(rf.numTrees, [20, 50])
        .addGrid(rf.maxDepth, [5, 10])
        .build(),
    }


def train_regression_models(train_df):
    """Повертає (best_models, tuning_info) після CrossValidator по кожній моделі."""
    models = get_regression_models()
    return cross_validate_models(
        models, get_regression_param_grids(models),
        regression_cv_evaluator(REGRESSION_LABEL_COL), train_df,
    )
