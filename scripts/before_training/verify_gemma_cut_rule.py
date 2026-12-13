#!/usr/bin/env python
"""Verify the SentencePiece cut rule against a tokenizer's own vocabulary.

A vocabulary token's text is the characters it covers, because the pipeline's only normalizer replaces ASCII
space with U+2581. A character boundary no vocabulary token holds is therefore one no token can span, so the
native encoder may merge either side of it independently and concatenate their ids. This script derives that
pair table from the vocabulary and then proves it the strict way: every vocabulary token's text spans several
such boundaries, so each must encode to the ids Hugging Face produces for it."""

import argparse
import logging
import shutil
import tempfile
from array import array
from pathlib import Path

from transformers import AutoTokenizer

from halo.data.preprocessed import native_packed_bpe
from halo.log import configure_cli_logging

logger = logging.getLogger(__name__)

_BATCH = 4096


def _held_boundaries(vocab: dict[str, int]) -> set[tuple[int, int]]:
    """Every adjacent pair of single-character symbols that some vocabulary token's text holds."""
    symbols = {token: index for token, index in vocab.items() if len(token) == 1}
    return {
        (symbols[left], symbols[right])
        for token in vocab
        for left, right in zip(token, token[1:], strict=False)
        if left in symbols and right in symbols
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path, help="a directory the pinned tokenizer loads from")
    args = parser.parse_args()
    configure_cli_logging()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    supported = native_packed_bpe._supported_state(tokenizer, for_fork=False)
    if supported is None or supported[1] != native_packed_bpe._Profile.SENTENCEPIECE:
        raise SystemExit("Not the SentencePiece profile, so the cut rule does not apply")
    state, profile = supported
    vocab = state["model"]["vocab"]
    table = array("I")
    table.frombytes(native_packed_bpe._cut_pairs(vocab))
    derived = {(table[index], table[index + 1]) for index in range(0, len(table), 2)}
    held = _held_boundaries(vocab)
    if derived != held:
        raise SystemExit(f"Cut table holds {len(derived)} pairs, the vocabulary holds {len(held)}")
    logger.info("Vocabulary %d tokens; %d adjacent symbol pairs some token holds", len(vocab), len(held))
    with tempfile.TemporaryDirectory(prefix="halo-cut-rule-") as scratch:
        candidate, _ = native_packed_bpe._build_encoders(shutil.which("gcc"), state, scratch, profile)
        texts = sorted(vocab)
        compared = declined_total = 0
        for start in range(0, len(texts), _BATCH):
            batch = texts[start : start + _BATCH]
            actual, declined = candidate(batch)
            declined_set = set(declined)
            declined_total += len(declined_set)
            expected = native_packed_bpe._encode_hf(tokenizer, batch)
            for index, ids in enumerate(actual):
                if index in declined_set:
                    continue
                if ids != expected[index]:
                    raise SystemExit(f"Native ids differ from Hugging Face for {batch[index][:120]!r}")
                compared += 1
    logger.info("%d vocabulary tokens encoded identically to Hugging Face; %d declined", compared, declined_total)


if __name__ == "__main__":
    main()
