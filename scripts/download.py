"""Download the PPG-BP dataset from figshare and verify the MD5.

The raw data is not committed. This fetches it into data/ and checks the
checksum against the published value.
"""
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://ndownloader.figshare.com/files/9441097"
MD5 = "3b8eae44f45799aeb3c5f55af8589828"
ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "data" / "PPG-BP_Database.zip"


def md5(path: Path) -> str:
    h = hashlib.md5()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    if not ZIP.exists():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, ZIP)
    got = md5(ZIP)
    if got != MD5:
        print(f"MD5 mismatch: {got} != {MD5}", file=sys.stderr)
        sys.exit(1)
    print(f"MD5 ok {got}")
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(ROOT / "data")
    print("extracted to data/'Data File'")


if __name__ == "__main__":
    main()
