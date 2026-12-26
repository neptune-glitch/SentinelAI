"""Download and validate the original multi-class NSL-KDD files."""

from __future__ import annotations

import csv
import sys
import urllib.error
import urllib.request
from pathlib import Path

try:
    from .schema import ATTACK_CLASSES
except ImportError:
    from schema import ATTACK_CLASSES


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
BASE_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master"
FILES = {"KDDTrain+.txt": 125_973, "KDDTest+.txt": 22_544}


def validate_file(path: Path, expected_rows: int) -> None:
    with path.open("r", encoding="utf-8", newline="") as source:
        sample = source.read(4096)
        source.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t")
        except csv.Error as error:
            raise RuntimeError(
                f"Could not identify the delimiter in {path.name}."
            ) from error
        rows = csv.reader(source, dialect)
        count = 0
        for count, row in enumerate(rows, start=1):
            if len(row) != 43:
                raise RuntimeError(
                    f"{path.name} row {count} has {len(row)} columns; expected 43."
                )
            label = row[41].strip().lower().rstrip(".").strip()
            if label not in ATTACK_CLASSES:
                raise RuntimeError(
                    f"{path.name} row {count} has unsupported attack label {row[41]!r}."
                )
        if count != expected_rows:
            raise RuntimeError(
                f"{path.name} has {count} rows; expected {expected_rows}."
            )


def download_file(name: str, expected_rows: int) -> None:
    destination = DATA_DIR / name
    temporary = destination.with_suffix(destination.suffix + ".part")
    url = f"{BASE_URL}/{name.replace('+', '%2B')}"

    request = urllib.request.Request(url, headers={"User-Agent": "SentinelAI/1.0"})
    try:
        with (
            urllib.request.urlopen(request, timeout=60) as response,
            temporary.open("wb") as output,
        ):
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        validate_file(temporary, expected_rows)
    except (OSError, urllib.error.URLError) as error:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download {name}: {error}") from error
    except RuntimeError:
        temporary.unlink(missing_ok=True)
        raise

    temporary.replace(destination)
    print(f"Downloaded and validated {destination}")


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        for name, expected_rows in FILES.items():
            download_file(name, expected_rows)
    except (OSError, RuntimeError) as error:
        print(f"Dataset download error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
