import shutil
import datetime
from pathlib import Path

SOURCE = Path("data/Reviews.csv")
RAW_DIR = Path("data/raw/reviews")

def ingest():
    today = datetime.date.today().isoformat()
    out_dir = RAW_DIR / f"ingest_date={today}"
    out_dir.mkdir(parents=True, exist_ok=True)

    dest = out_dir / "Reviews.csv"
    shutil.copy(SOURCE, dest)
    print(f"Raw file saved: {dest}")
    return str(dest)

if __name__ == "__main__":
    ingest()