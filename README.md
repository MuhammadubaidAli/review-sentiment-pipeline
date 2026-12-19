# Review Sentiment Pipeline

End-to-end sentiment analysis pipeline on Amazon Fine Food Reviews:
ingest → clean → train (TF-IDF + Logistic Regression) → MLflow tracking → FastAPI serving.

## Dataset
Amazon Fine Food Reviews (Kaggle): https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews
Download `Reviews.csv` and place it in `data/`. The dataset is not included in this repo.

## Setup
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt

## Run
    python src/clean.py          # ingest + clean -> data/curated/
    python src/train.py          # train, logs to MLflow
    mlflow ui                    # view experiments
    uvicorn app.api:app --reload # serve API at /docs

## Design choices
- Time-based train/test split (older reviews train, newer test)
- Negation words (not, no, nor) kept out of stopwords
- class_weight="balanced" for imbalanced labels

## Results
Add your accuracy / F1 from train.py here.