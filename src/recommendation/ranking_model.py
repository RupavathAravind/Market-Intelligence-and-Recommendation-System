import pandas as pd
from pathlib import Path

from xgboost import XGBRanker

from src.database.connection import engine
from src.recommendation.model import FEATURE_COLUMNS, TARGET_COLUMN


MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "xgboost_ranker.json"

TRAIN_END = "2026-01-01"


def load_training_data():
    columns = ", ".join(
        [
            "ticker",
            "date",
            *FEATURE_COLUMNS,
            TARGET_COLUMN,
        ]
    )

    query = f"""
        SELECT {columns}
        FROM recommendation_training_data
        ORDER BY date, ticker
    """

    return pd.read_sql(query, engine)


def prepare_ranking_data(df):

    df = df.dropna(
        subset=FEATURE_COLUMNS + [TARGET_COLUMN]
    ).copy()

    # Create a cross-sectional relevance score.
    #
    # Higher future return = higher relevance.
    #
    # Ranking is performed independently for each date.
    df["relevance"] = (
        df.groupby("date")[TARGET_COLUMN]
        .rank(
            method="average",
            ascending=True,
        )
    )

    return df


def split_data(df):

    split_date = pd.Timestamp(TRAIN_END).date()

    train_mask = (
        df["date"] < split_date
    )

    validation_mask = (
        df["date"] >= split_date
    )

    train_df = df.loc[train_mask].copy()
    validation_df = df.loc[validation_mask].copy()

    return train_df, validation_df


def build_groups(df):

    return (
        df.groupby("date")
        .size()
        .tolist()
    )


def train_ranking_model():

    print("Loading ranking dataset...")

    df = load_training_data()

    print(
        f"Loaded {len(df)} rows."
    )

    df = prepare_ranking_data(df)

    print(
        f"Rows after removing missing values: "
        f"{len(df)}"
    )

    train_df, validation_df = split_data(df)

    print(
        f"Training rows: {len(train_df)}"
    )

    print(
        f"Validation rows: {len(validation_df)}"
    )

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["relevance"]

    X_validation = validation_df[FEATURE_COLUMNS]
    y_validation = validation_df["relevance"]

    train_groups = build_groups(train_df)
    validation_groups = build_groups(
        validation_df
    )

    print(
        f"Training ranking groups: "
        f"{len(train_groups)}"
    )

    print(
        f"Validation ranking groups: "
        f"{len(validation_groups)}"
    )

    model = XGBRanker(
        objective="rank:ndcg",
        eval_metric="ndcg",
        n_estimators=500,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )

    train_qid = (
    train_df["date"]
    .astype(str)
    .factorize()[0]
)

    validation_qid = (
        validation_df["date"]
        .astype(str)
        .factorize()[0]
    )

    model.fit(
        X_train,
        y_train,
        qid=train_qid,
        eval_set=[
            (X_validation, y_validation)
        ],
        eval_qid=[
            validation_qid
        ],
        verbose=False,
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.save_model(MODEL_PATH)

    print(
        f"\nRanking model saved to: "
        f"{MODEL_PATH}"
    )

    return model


if __name__ == "__main__":
    train_ranking_model()
