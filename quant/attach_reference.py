"""Attach reference solutions to a params-only records JSONL, in parallel.

Run: python -m quant.attach_reference --records params.jsonl --out records.jsonl [--workers N]
"""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from quant.reference import solve
from quant.schema import Record


def _attach(record: Record) -> Record:
    return {**record, "reference": solve(record)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.records.read_text().splitlines() if line.strip()]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        solved = list(pool.map(_attach, records, chunksize=4))
    with args.out.open("w", encoding="utf-8") as out:
        for record in solved:
            out.write(json.dumps(record, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
