"""Native packed raw-text tokenization over Arrow buffers inside a single-process bake."""

import logging
import threading
import uuid
from _thread import LockType
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
from datasets import Dataset
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import is_single_process_scratch_map, resolve_map_num_proc
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.native_packed_bpe import FlatWorker, encode_packed_bpe, take_flat_encoder
from halo.runtime.ranks import get_global_rank

logger = logging.getLogger(__name__)

_BATCH_ROWS = 512


def _encode_batch(
    flat: FlatWorker,
    tokenizer: PreTrainedTokenizerFast,
    hf_lock: LockType,
    array: pa.Array,
    start: int,
    count: int,
    eos_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    offsets, ids, declined = flat(array, start, count, eos_id)
    bounds = np.frombuffer(offsets, dtype=np.int32)
    values = np.frombuffer(ids, dtype=np.int32)
    if declined:
        with hf_lock:
            encoded = encode_packed_bpe([array[start + row].as_py() for row in declined], tokenizer=tokenizer)
        if eos_id >= 0:
            for row in encoded:
                row.append(eos_id)
        recovered = dict(zip(declined, encoded, strict=True))
        rows = [
            np.asarray(recovered[row], dtype=np.int32) if row in recovered else values[bounds[row] : bounds[row + 1]]
            for row in range(count)
        ]
        lengths = [len(row) for row in rows if len(row)]
        if sum(lengths) > np.iinfo(np.int32).max:
            raise OverflowError("Flat tokenization batch exceeds Arrow list offsets")
        bounds = np.empty(len(lengths) + 1, dtype=np.int32)
        bounds[0] = 0
        np.cumsum(lengths, out=bounds[1:])
        return bounds, np.concatenate(rows)
    keep = bounds[:-1] < bounds[1:]
    if not keep.all():
        bounds = bounds[np.append(keep, True)]
    return bounds, values


def _build_tokenized_split(parts: list[tuple[np.ndarray, np.ndarray]]) -> Dataset:
    # Every retained row has an all-ones mask, so the chunks can share one immutable buffer.
    ones = pa.array(np.ones(max(len(values) for _, values in parts), dtype=np.int8))
    ids, masks = [], []
    for bounds, values in parts:
        if len(bounds) == 1:
            continue
        offsets = pa.array(bounds)
        ids.append(pa.ListArray.from_arrays(offsets, pa.array(values)))
        masks.append(pa.ListArray.from_arrays(offsets, ones.slice(0, len(values))))
    table = pa.table(
        {
            "input_ids": pa.chunked_array(ids, type=pa.list_(pa.int32())),
            "attention_mask": pa.chunked_array(masks, type=pa.list_(pa.int8())),
        }
    )
    # Scratch outputs do not seed a later map cache. Avoid hashing the corpus to construct an ephemeral Dataset.
    return Dataset(table, fingerprint=uuid.uuid4().hex)


def try_tokenize_packed_text(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerFast,
    config: PreprocessingConfig,
    split_name: str,
    *,
    scratch_dir: str,
) -> Dataset | None:
    """Tokenize and reject empty rows in process, or return None to keep the existing packed-text map."""
    if (
        config.mode != "text"
        or not config.pack_sequences
        or config.tokenizer_backend != "hf"
        or config.train_on_completions_only
        or not is_single_process_scratch_map()
        or dataset._indices is not None
        or dataset.format["type"] is not None
        or config.text_field not in dataset.column_names
        or not len(dataset)
        or not isinstance(tokenizer, PreTrainedTokenizerFast)
    ):
        return None
    column = dataset.data.column(config.text_field)
    if not (pa.types.is_string(column.type) or pa.types.is_large_string(column.type)):
        return None
    workers = resolve_map_num_proc(config.num_proc)
    factory = take_flat_encoder(tokenizer, scratch_dir=scratch_dir, num_proc=workers)
    if factory is None:
        return None

    eos = tokenizer.eos_token_id if config.append_eos else None
    eos_id = -1 if eos is None else eos
    batches = [
        (chunk, start, min(_BATCH_ROWS, len(chunk) - start))
        for chunk in column.chunks
        for start in range(0, len(chunk), _BATCH_ROWS)
    ]
    hf_lock = threading.Lock()
    local = threading.local()

    def encode_batch(batch: tuple[pa.Array, int, int]) -> tuple[np.ndarray, np.ndarray]:
        if not hasattr(local, "flat"):
            local.flat = factory()
        return _encode_batch(local.flat, tokenizer, hf_lock, *batch, eos_id)

    operation = f"map operation (tokenizing {split_name})"
    rank = get_global_rank()
    logger.info("[%s] Main (rank %d)...", operation, rank)
    try:
        if workers == 1 or len(batches) == 1:
            parts = list(map(encode_batch, batches))
        else:
            with ThreadPoolExecutor(max_workers=min(workers, len(batches))) as pool:
                parts = list(pool.map(encode_batch, batches))
        tokenized = _build_tokenized_split(parts)
    except (BufferError, MemoryError, OverflowError, RuntimeError, ValueError) as exc:
        logger.warning("Flat packed-text BPE failed (%s); using the existing map", exc)
        return None
    logger.info("[%s] Main (rank %d) completed", operation, rank)
    return tokenized
