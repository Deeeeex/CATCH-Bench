"""Stream stage inputs and publish a completed stage atomically."""

import gzip
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


def rows(path):
    path = Path(path)
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as parquet
        except ImportError as error:
            raise ValueError(
                'Install the Parquet extra: pip install ".[parquet]"'
            ) from error
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=8):
            yield from batch.to_pylist()
        return
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as error:
                raise ValueError(f"{path}:{number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected an object")
            yield row


def keyed(path):
    seen = set()
    for row in rows(path):
        key = row.get("case_id")
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError(f"{path}: missing or duplicate case_id {key!r}")
        seen.add(key)
        yield key, row


@contextmanager
def output_file(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temp = Path(handle.name)
        try:
            yield handle
            handle.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def write_rows(path, records):
    with output_file(path) as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
