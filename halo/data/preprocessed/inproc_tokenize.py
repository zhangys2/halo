"""Tokenize a packed raw-text split into Arrow columns in one process, on a thread pool.

The bake's map forks one worker per CPU, ships every batch of examples through the fork pickler, gathers dicts of
Python lists and writes a map cache file. The native encoder already writes ids faster than that, and it can read the
text column's own Arrow buffers and write int32 buffers with the GIL released, so one process fills the same two
columns with no pickling, no per-example Python layer and no cache file. Row content is unchanged: the same native
encoder, the same rejection rows for a row that is not usable, the same eos append, and Hugging Face for the few rows
the native encoder declines.

Used only inside the ephemeral bake on a single process; every other caller keeps the forked map path.
"""

import hashlib
import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pyarrow as pa
from datasets import Dataset
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import dataset_map_scratch_active, resolve_map_num_proc
from halo.data.preprocessed import native_packed_bpe as native
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.runtime.ranks import get_global_rank

logger = logging.getLogger(__name__)

# Rows per encoder call. The row function is row-local (nothing is inferred across a batch), so this trades call
# overhead against peak memory: 512 FineWeb rows are a few MB of text and ~0.5M ids.
_BATCH_ROWS = 512

# (Array for one batch's rows, first row, row count, eos id or -1) -> (offsets, int32 ids, declined rows).
type _Flat = Callable[[pa.Array, int, int, int], tuple[bytes, bytes, list[int]]]

_warmed: tuple[int, _Flat] | None = None
_warmed_lock = threading.Lock()


def _rows_from_buffers(offsets: bytes, ids: bytes, rows: int) -> list[list[int]]:
    """The per-row ids a flat call returned, for the probe and for a batched fallback."""
    bounds = np.frombuffer(offsets, dtype=np.int32)
    values = np.frombuffer(ids, dtype=np.int32)
    return [values[bounds[row] : bounds[row + 1]].tolist() for row in range(rows)]


def _probe(tokenizer: PreTrainedTokenizerFast, flat: _Flat) -> bool:
    """Whether the flat encoder returns exactly what Hugging Face returns for the startup probe rows."""
    texts = list(native._PROBE)
    profile = native._supported_state(tokenizer, for_fork=False)
    if profile is not None and profile[1]:
        texts.extend(native._O200K_PROBE)
    probe = pa.array(texts, type=pa.string())
    offsets, ids, declined = flat(probe, 0, len(probe), -1)
    rows = _rows_from_buffers(offsets, ids, len(probe))
    for index in declined:
        rows[index] = native._encode_hf(tokenizer, [texts[index]])[0]
    return rows == native._encode_hf(tokenizer, texts)


def warm_flat_encoder(tokenizer: Any, *, scratch_dir: str) -> None:
    """Build the encoders the bake will use, so the compile overlaps the input load. A no-op off the packed-text path.

    ``native.warm_packed_bpe`` has already built and checked them; this only proves the flat one on the probe rows,
    which is cheap because its engine is the one that build produced."""
    if isinstance(tokenizer, PreTrainedTokenizerFast):
        flat = native.take_flat_encoder(tokenizer)
        if flat is not None:
            if not _probe(tokenizer, flat):
                logger.warning("The flat native BPE failed its startup probe; tokenizing with the forked map")
                return
            with _warmed_lock:
                globals()["_warmed"] = (id(tokenizer), flat)


def _take(tokenizer: PreTrainedTokenizerFast, *, scratch_dir: str) -> _Flat | None:
    """The warmed encoder for this tokenizer, else one built now; consumed once, since the caller holds it."""
    global _warmed
    with _warmed_lock:
        warmed, _warmed = _warmed, None
    if warmed is not None and warmed[0] == id(tokenizer):
        return warmed[1]
    flat = native.build_flat_encoder(tokenizer, scratch_dir=scratch_dir)
    if flat is None or not _probe(tokenizer, flat):
        return None
    return flat


def supports_inproc_tokenization(dataset: Dataset, tokenizer: Any, config: PreprocessingConfig) -> bool:
    """Whether this split can be tokenized in process: a packed raw-text split of an unindexed string column."""
    if config.mode != "text" or not config.pack_sequences or config.tokenizer_backend != "hf":
        return False
    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        return False
    if not dataset_map_scratch_active() or dataset._indices is not None:
        return False
    if config.text_field not in dataset.column_names:
        return False
    column = dataset.data.column(config.text_field)
    return bool(pa.types.is_string(column.type) or pa.types.is_large_string(column.type))


# The ids of the row a dropped example emits, as the map emits it: ``[0]``, dropped again by the reject filter.
_REJECTION_IDS = np.zeros(1, dtype=np.int32)


def _encode_batch(
    flat: _Flat,
    tokenizer: PreTrainedTokenizerFast,
    array: pa.Array,
    start: int,
    count: int,
    eos_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(offsets, values, rejection token offsets)`` for ``count`` rows starting at ``start``."""
    offsets, ids, declined = flat(array, start, count, eos_id)
    bounds = np.frombuffer(offsets, dtype=np.int32)
    values = np.frombuffer(ids, dtype=np.int32)
    counts = np.diff(bounds)
    keep = counts > 0
    if not declined and keep.all():
        return bounds, values, np.zeros(0, dtype=np.int32)
    # Rare: a row Hugging Face must encode (a lone surrogate, an added token, an over-long piece) or a row with no
    # ids at all. Rebuild this batch row by row so the insertion cannot shift any other row's ids. A row with no ids
    # takes the map's ``[0]`` / ``[0]`` rejection row; ``reject_at`` is that row's token offset so the mask stays 0.
    rows: list[np.ndarray] = []
    reject_at: list[int] = []
    cursor = 0
    declined_rows = set(declined)
    for row in range(count):
        if row in declined_rows:
            text = array[start + row].as_py()
            encoded = list(native._encode_hf(tokenizer, [text])[0])
            if eos_id >= 0:
                encoded.append(eos_id)
            if encoded:
                rows.append(np.asarray(encoded, dtype=np.int32))
            else:
                rows.append(_REJECTION_IDS)
                reject_at.append(cursor)
        elif counts[row]:
            rows.append(values[bounds[row] : bounds[row + 1]])
        else:
            rows.append(_REJECTION_IDS)
            reject_at.append(cursor)
        cursor += len(rows[-1])
    rebuilt_offsets = np.zeros(len(rows) + 1, dtype=np.int32)
    np.cumsum([len(row) for row in rows], out=rebuilt_offsets[1:])
    rebuilt_values = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int32)
    return rebuilt_offsets, rebuilt_values, np.asarray(reject_at, dtype=np.int32)


def tokenize_packed_text_inproc(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerFast,
    config: PreprocessingConfig,
    split_name: str,
    *,
    scratch_dir: str,
) -> tuple[Dataset, int] | None:
    """``(the tokenized split, rows it rejected)``, or None when the flat encoder is unavailable (the caller then runs
    the forked map). A null or empty row emits the ``[0]`` rejection row, exactly as the map's processor does."""
    if not supports_inproc_tokenization(dataset, tokenizer, config):
        return None
    flat = _take(tokenizer, scratch_dir=scratch_dir)
    if flat is None:
        return None

    column = dataset.data.column(config.text_field)
    eos_id = tokenizer.eos_token_id if config.append_eos else -1
    if eos_id is None:
        eos_id = -1
    workers = max(1, resolve_map_num_proc(config.num_proc))

    batches: list[tuple[pa.Array, int, int]] = []
    for chunk in column.chunks:
        for start in range(0, len(chunk), _BATCH_ROWS):
            batches.append((chunk, start, min(_BATCH_ROWS, len(chunk) - start)))

    operation_name = f"map operation (tokenizing {split_name})"
    logger.info(f"[{operation_name}] Main (rank {get_global_rank()})...")
    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(batches)))) as pool:
        parts = list(
            pool.map(
                lambda item: _encode_batch(flat, tokenizer, item[0], item[1], item[2], eos_id),
                batches,
            )
        )

    offset_parts: list[np.ndarray] = []
    values_parts: list[np.ndarray] = []
    rejected: list[int] = []
    running = 0
    for bounds, values, reject_at in parts:
        offset_parts.append(bounds[:-1] + running)
        values_parts.append(values)
        if len(values) == 0 or bounds[-1] != len(values):
            raise ValueError(f"Flat tokenization of '{split_name}' returned inconsistent ids for a batch")
        if len(reject_at):
            rejected.extend((reject_at + running).tolist())
        running += int(bounds[-1])
    offsets = np.concatenate(offset_parts + [np.array([running], dtype=np.int32)]).astype(np.int32, copy=False)
    values = np.concatenate(values_parts) if values_parts else np.zeros(0, dtype=np.int32)
    if len(offsets) != len(dataset) + 1 or len(values) != running:
        raise ValueError(f"Flat tokenization of '{split_name}' lost rows: {len(offsets) - 1} of {len(dataset)}")

    mask = np.ones(running, dtype=np.int64)
    if rejected:
        mask[np.asarray(rejected, dtype=np.int64)] = 0

    array_offsets = pa.Array.from_buffers(pa.int32(), len(offsets), [None, pa.py_buffer(offsets)])
    table = pa.table(
        {
            "input_ids": pa.ListArray.from_arrays(
                array_offsets, pa.Array.from_buffers(pa.int32(), len(values), [None, pa.py_buffer(values)])
            ),
            "attention_mask": pa.ListArray.from_arrays(
                array_offsets, pa.Array.from_buffers(pa.int64(), len(mask), [None, pa.py_buffer(mask)])
            ),
        }
    )
    fingerprint = hashlib.md5(
        f"{dataset._fingerprint}|inproc|{split_name}|{config.text_field}|{len(table)}|{running}|{workers}".encode()
    ).hexdigest()
    logger.info(f"[{operation_name}] Main (rank {get_global_rank()}) completed")
    return Dataset(table, fingerprint=fingerprint), len(rejected)
