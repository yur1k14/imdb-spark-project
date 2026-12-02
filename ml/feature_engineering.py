from pyspark.ml import Pipeline
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql.functions import col, element_at, log1p

from extract import title_basics_df, title_ratings_df

RATING_THRESHOLD = 7.0
MIN_VOTES = 1000
NUMERIC_FEATURES = ["startYear", "runtimeMinutes", "log_num_votes"]


def build_modeling_dataset(min_votes=MIN_VOTES):
    dataset = title_basics_df.join(title_ratings_df, "tconst").filter(
        col("numVotes") >= min_votes
    ).withColumn(
        "primary_genre", element_at(col("genres"), 1)
    ).withColumn(
        "log_num_votes", log1p(col("numVotes"))
    ).select(
        "startYear", "runtimeMinutes", "titleType", "isAdult",
        "primary_genre", "log_num_votes", "averageRating"
    ).dropna()

    return dataset.withColumn(
        "is_high_rated", (col("averageRating") >= RATING_THRESHOLD).cast("integer")
    )


def build_preprocessing_pipeline():

    title_type_indexer = StringIndexer(
        inputCol="titleType", outputCol="titleTypeIndex", handleInvalid="keep"
    )
    genre_indexer = StringIndexer(
        inputCol="primary_genre", outputCol="primaryGenreIndex", handleInvalid="keep"
    )
    encoder = OneHotEncoder(
        inputCols=["titleTypeIndex", "primaryGenreIndex"],
        outputCols=["titleTypeVec", "primaryGenreVec"]
    )

    numeric_assembler = VectorAssembler(
        inputCols=NUMERIC_FEATURES,
        outputCol="numericFeatures"
    )
    scaler = StandardScaler(inputCol="numericFeatures", outputCol="scaledNumericFeatures")

    final_assembler = VectorAssembler(
        inputCols=["scaledNumericFeatures", "titleTypeVec", "primaryGenreVec", "isAdult"],
        outputCol="features"
    )

    return Pipeline(stages=[
        title_type_indexer, genre_indexer, encoder,
        numeric_assembler, scaler, final_assembler
    ])


def prepare_train_test_data(seed=42, min_votes=MIN_VOTES):

    dataset = build_modeling_dataset(min_votes=min_votes)
    pipeline = build_preprocessing_pipeline()
    featurized = pipeline.fit(dataset).transform(dataset)

    return featurized.randomSplit([0.8, 0.2], seed=seed)
