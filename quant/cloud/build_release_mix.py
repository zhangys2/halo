"""Rebuild the submitted 2,394 rows from the three pinned training archives."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

SOURCES = {
    "baseline": "25027abc84180f9dca7739b0a0c643d2948e4598f302c3c9b8198c0f6c926bed",
    "supplement": "6f6afb6ccfe793bfbff090b2ccc98efcf60d125357e9f89fa18de5d35c3ff677",
    "provenance": "e9d9d0b2ab32f9698e318c23d91b8d39d86976dd6f01810f6e6425016b9a5dfe",
}
RELEASE_SHA256 = "202956c029090b40bdf37b1703efaaac9cdfa7de34bfeb9ebe5b428bc6e7d192"


def stratified(rows, count):
    buckets = defaultdict(list)
    for item in rows:
        row, _ = item
        buckets[row["difficulty"], row["n_dividends"]].append(item)
    quotas = {key: divmod(count * len(items), len(rows)) for key, items in buckets.items()}
    remaining = count - sum(n for n, _ in quotas.values())
    extras = set(sorted(quotas, key=lambda key: (-quotas[key][1], key))[:remaining])
    selected = []
    for key, items in buckets.items():
        items.sort(key=lambda item: (sha256(f"sft-v3-mix-42:{item[0]['record_id']}".encode()).digest(), item[0]["record_id"]))
        selected.extend(items[:quotas[key][0] + (key in extras)])
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (*SOURCES, "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    data = {}
    for name, expected in SOURCES.items():
        data[name] = getattr(args, name).read_bytes()
        if sha256(data[name]).hexdigest() != expected:
            raise ValueError(f"Unexpected pinned {name} bytes")
    hard_puts, other_puts, calls = [], [], []
    for raw, line in zip(data["supplement"].splitlines(keepends=True), data["provenance"].splitlines(), strict=True):
        row = json.loads(line)
        if row["overlaps_frozen_prompt"]:
            continue
        if row["option_type"] == "call":
            calls.append((row, raw))
        else:
            (hard_puts if row["difficulty"] == "hard" else other_puts).append((row, raw))
    if (len(hard_puts), len(other_puts), len(calls)) != (104, 320, 362):
        raise ValueError("Unexpected training strata")
    selected = hard_puts + stratified(other_puts, 196) + stratified(calls, 180)
    selected.sort(key=lambda item: item[0]["record_seed"])
    mix = data["baseline"] + b"".join(raw for _, raw in selected)
    if sha256(mix).hexdigest() != RELEASE_SHA256 or mix.count(b"\n") != 2394:
        raise ValueError("Rebuilt mix differs from the trained data")
    with args.output.open("xb") as f:
        f.write(mix)
    print(f"{RELEASE_SHA256}  {args.output}")


if __name__ == "__main__":
    main()
