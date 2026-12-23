from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
DEST = DATA_DIR / "titanic.csv"

if DEST.exists() and DEST.stat().st_size > 1000:
    print(f"Dataset already exists: {DEST}")
else:
    print("Downloading Titanic dataset...")
    urlretrieve(URL, DEST)
    print(f"Saved: {DEST}")
