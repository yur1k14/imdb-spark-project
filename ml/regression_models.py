from pyspark.ml.regression import DecisionTreeRegressor, LinearRegression, RandomForestRegressor

REGRESSION_LABEL_COL = "averageRating"


def get_regression_models():

    return {
        "LinearRegression": LinearRegression(
            featuresCol="features", labelCol=REGRESSION_LABEL_COL
        ),
        "DecisionTreeRegressor": DecisionTreeRegressor(
            featuresCol="features", labelCol=REGRESSION_LABEL_COL, seed=42
        ),
        "RandomForestRegressor": RandomForestRegressor(
            featuresCol="features", labelCol=REGRESSION_LABEL_COL, seed=42
        ),
    }


def train_regression_models(train_df):

    return {
        name: model.fit(train_df)
        for name, model in get_regression_models().items()
    }
