"""Download the UCI Individual Household Electric Power Consumption dataset (about 20 MB zipped).

Usage:  python src/download_data.py
"""
import urllib.request
import zipfile

from config import DATA_DIR, DATA_URL, RAW_TXT, RAW_ZIP


def download_dataset() -> None:
    """Fetch the zip from the UCI repository (if not present) and extract the text file."""
    DATA_DIR.mkdir(exist_ok=True)
    if RAW_TXT.exists():
        print(f"Already present: {RAW_TXT}")
        return
    if not RAW_ZIP.exists():
        print(f"Downloading {DATA_URL}")
        urllib.request.urlretrieve(DATA_URL, RAW_ZIP)
    with zipfile.ZipFile(RAW_ZIP) as archive:
        archive.extract(RAW_TXT.name, DATA_DIR)
    print(f"Extracted {RAW_TXT} ({RAW_TXT.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    download_dataset()
