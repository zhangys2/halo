"""Rebuild the submitted 3,891 rows from the published v3 corpus and the added v5 rows.

Both inputs are public: the v3 dataset's `train.jsonl` and the v5 dataset's `added-rows.jsonl`.
The v5 mix is the v3 corpus unchanged followed by the added rows in `record_id` order, with no
upweighting, so the rebuild is a byte concatenation plus the checks below.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

SOURCES = {
    "prefix": "202956c029090b40bdf37b1703efaaac9cdfa7de34bfeb9ebe5b428bc6e7d192",
    "added": "8ae12a008aa7cf7e3fb255392c56117f9f8c3105f3ab88d53be89a61abdd655d",
}
RELEASE_SHA256 = "ad0046d879404e1bca4378e2773a72baa4e55790b76d8567da3d7999c929f6a5"
ROWS = 3891
PREFIX_ROWS = 2394
TASK_A_ROWS = 1287
TASK_A_MARKER = "raw SVI"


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
    if data["prefix"].count(b"\n") != PREFIX_ROWS or data["added"].count(b"\n") != ROWS - PREFIX_ROWS:
        raise ValueError("Unexpected row counts in the inputs")
    mix = data["prefix"] + data["added"]
    if sha256(mix).hexdigest() != RELEASE_SHA256 or mix.count(b"\n") != ROWS:
        raise ValueError("Rebuilt mix differs from the trained data")

    prompts, task_a = set(), 0
    for line in mix.splitlines():
        row = json.loads(line)
        messages = row["messages"]
        if [message["role"] for message in messages] != ["user", "assistant"]:
            raise ValueError("Unexpected message roles in the mix")
        prompt, answer = messages[0]["content"], messages[1]["content"]
        if not answer.strip():
            raise ValueError("Empty answer in the mix")
        if prompt in prompts:
            raise ValueError("Duplicate prompt in the mix")
        prompts.add(prompt)
        task_a += TASK_A_MARKER in prompt
    if (len(prompts), task_a) != (ROWS, TASK_A_ROWS):
        raise ValueError("Unexpected prompt or Task A counts")

    with args.output.open("xb") as f:
        f.write(mix)
    print(f"{RELEASE_SHA256}  {args.output}")


if __name__ == "__main__":
    main()
