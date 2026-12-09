import re

from pyspark.ml import Pipeline
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql.functions import array_contains, col, explode, log1p

from extract import title_basics_df, title_ratings_df

RATING_THRESHOLD = 7.0
MIN_VOTES = 1000
MIN_RUNTIME_MINUTES = 1
MAX_RUNTIME_MINUTES = 300
MIN_GENRE_TITLES = 500
NUMERIC_FEATURES = ["startYear", "runtimeMinutes", "log_num_votes"]
GENRE_COL_PREFIX = "genre_"


def build_modeling_dataset(min_votes=MIN_VOTES):
    dataset = title_basics_df.join(title_ratings_df, "tconst").filter(
        (col("numVotes") >= min_votes)
        & col("runtimeMinutes").between(MIN_RUNTIME_MINUTES, MAX_RUNTIME_MINUTES)
    ).withColumn(
        "log_num_votes", log1p(col("numVotes"))
    ).select(
        "startYear", "runtimeMinutes", "titleType", "isAdult",
        "genres", "log_num_votes", "averageRating"
    ).dropna()

    return dataset.withColumn(
        "is_high_rated", (col("averageRating") >= RATING_THRESHOLD).cast("integer")
    )


def genre_column_name(genre):
    # "Sci-Fi" -> "genre_Sci_Fi": дефіс у назві колонки незручний для VectorAssembler/SQL
    return GENRE_COL_PREFIX + re.sub(r"\W", "_", genre)


def get_frequent_genres(df, min_titles=MIN_GENRE_TITLES):
    rows = (df.select(explode("genres").alias("genre"))
            .groupBy("genre").count()
            .filter(col("count") >= min_titles)
            .orderBy("genre")
            .collect())
    return [row["genre"] for row in rows]


def add_genre_columns(df, genres):
    for genre in genres:
        df = df.withColumn(genre_column_name(genre), array_contains(col("genres"), genre).cast("double"))
    return df


def build_preprocessing_pipeline(genre_cols):

    title_type_indexer = StringIndexer(
        inputCol="titleType", outputCol="titleTypeIndex", handleInvalid="keep"
    )
    encoder = OneHotEncoder(
        inputCols=["titleTypeIndex"],
        outputCols=["titleTypeVec"]
    )

    numeric_assembler = VectorAssembler(
        inputCols=NUMERIC_FEATURES,
        outputCol="numericFeatures"
    )
    scaler = StandardScaler(inputCol="numericFeatures", outputCol="scaledNumericFeatures")

    final_assembler = VectorAssembler(
        inputCols=["scaledNumericFeatures", "titleTypeVec", *genre_cols, "isAdult"],
        outputCol="features"
    )

    return Pipeline(stages=[
        title_type_indexer, encoder,
        numeric_assembler, scaler, final_assembler
    ])


def prepare_train_test_data(seed=42, min_votes=MIN_VOTES):

    dataset = build_modeling_dataset(min_votes=min_votes).cache()
    # Спочатку split на сирих даних, щоб статистики StringIndexer/StandardScaler
    # і список жанрів рахувалися лише по train (без витоку з test).
    raw_train, raw_test = dataset.randomSplit([0.8, 0.2], seed=seed)

    genres = get_frequent_genres(raw_train)
    genre_cols = [genre_column_name(g) for g in genres]
    raw_train = add_genre_columns(raw_train, genres)
    raw_test = add_genre_columns(raw_test, genres)

    pipeline_model = build_preprocessing_pipeline(genre_cols).fit(raw_train)

    return pipeline_model.transform(raw_train), pipeline_model.transform(raw_test)
