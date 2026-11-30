from pyspark.ml.classification import DecisionTreeClassifier, LogisticRegression, RandomForestClassifier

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


def train_classification_models(train_df):

    return {
        name: model.fit(train_df)
        for name, model in get_classification_models().items()
    }
