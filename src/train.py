import joblib
import mlflow
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, classification_report)

def train(data_path="data/curated/reviews.parquet",
          model_path="models/sentiment_model.joblib"):
    df = pd.read_parquet(data_path).sort_values("review_date")

    # time-based split: purane reviews train, naye reviews test
    split = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:split], df.iloc[split:]

    params = {"max_features": 50000, "ngram_range": "1-2",
              "min_df": 5, "C": 1.0, "class_weight": "balanced"}

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=params["max_features"],
                                  ngram_range=(1, 2),
                                  min_df=params["min_df"])),
        ("clf", LogisticRegression(C=params["C"], max_iter=1000,
                                   class_weight=params["class_weight"])),
    ])

    mlflow.set_experiment("review-sentiment")
    with mlflow.start_run():
        mlflow.log_params(params)
        mlflow.log_param("train_rows", len(train_df))
        mlflow.log_param("test_rows", len(test_df))

        pipe.fit(train_df["clean_text"], train_df["label"])
        preds = pipe.predict(test_df["clean_text"])

        metrics = {
            "accuracy": accuracy_score(test_df["label"], preds),
            "precision": precision_score(test_df["label"], preds),
            "recall": recall_score(test_df["label"], preds),
            "f1": f1_score(test_df["label"], preds),
        }
        mlflow.log_metrics(metrics)
        print(classification_report(test_df["label"], preds,
                                    target_names=["negative", "positive"]))

        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, model_path)
        mlflow.log_artifact(model_path)
        print("Metrics:", {k: round(v, 4) for k, v in metrics.items()})

if __name__ == "__main__":
    train()