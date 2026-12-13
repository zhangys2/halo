"""Native packed raw-text tokenization over Arrow buffers inside a single-process bake."""

import logging
import threading
import uuid
from _thread import LockType
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType

import numpy as np
import pyarrow as pa
from datasets import Dataset
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import is_single_process_scratch_map, resolve_map_num_proc
from halo.data.preprocessed import native_packed_bpe as native
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.native_packed_bpe import FlatWorker, encode_packed_bpe, take_flat_encoder
from halo.runtime.ranks import get_global_rank

logger = logging.getLogger(__name__)

_BATCH_ROWS = 512

# The ids of a rejected row, as the map emits it: ``[0]``, dropped again by the reject filter.
_REJECTION_IDS = np.zeros(1, dtype=np.int32)


def build_verified_flat_encoder(tokenizer: PreTrainedTokenizerFast, module: ModuleType) -> FlatWorker | None:
    """Bind and probe the already compiled flat encoder, or decline unsupported or disagreeing tokenizers.

    Gemma's flat workers are per-thread (each owns its memo/scratch), so the returned callable dispatches to a
    thread-local worker created from the compiled factory. The probe is Gemma's SentencePiece probe, the only
    profile with a flat encoder, verified exactly as :func:`native_packed_bpe._build_native` verifies it.
    """
    factory = native.build_compiled_flat_encoder(tokenizer, module)
    if factory is None:
        return None
    probe = [*native._PROBE, *native._SENTENCEPIECE_PROBE]
    try:
        native._verify_flat_probe(factory, probe, native._encode_hf(tokenizer, probe))
    except Exception as exc:
        logger.warning("The flat native BPE failed its startup probe (%s); using the regular bake", exc)
        return None
    local = threading.local()

    def flat(array: pa.Array, start: int, count: int, eos_id: int) -> tuple[bytes, bytes, list[int]]:
        if not hasattr(local, "worker"):
            local.worker = factory()
        return local.worker(array, start, count, eos_id)

    return flat


def encode_text_batch(
    flat: FlatWorker,
    tokenizer: PreTrainedTokenizerFast,
    array: pa.Array,
    start: int,
    count: int,
    eos_id: int,
    *,
    preserve_rejections: bool = True,
    hf_lock: LockType | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return flat ids, offsets and rejected row indices; rejected ids are ``[0]`` or empty as requested."""
    offsets, ids, declined = flat(array, start, count, eos_id)
    bounds = np.frombuffer(offsets, dtype=np.int32)
    values = np.frombuffer(ids, dtype=np.int32)
    counts = np.diff(bounds)
    if not declined:
        if not preserve_rejections:
            return bounds, values, np.flatnonzero(counts == 0).tolist()
        if counts.all():
            return bounds, values, []
    # Rare: a row Hugging Face must encode (an added token, an over-long piece) or a row with no ids at all.
    # Rebuild this batch row by row so the insertion cannot shift any other row's ids.
    if declined:
        texts = [array[start + row].as_py() for row in declined]
        if hf_lock is not None:
            with hf_lock:
                encoded_rows = encode_packed_bpe(texts, tokenizer=tokenizer)
        else:
            encoded_rows = encode_packed_bpe(texts, tokenizer=tokenizer)
        fallback = dict(zip(declined, encoded_rows, strict=True))
    else:
        fallback = {}
    rows: list[np.ndarray] = []
    rejected: list[int] = []
    for row in range(count):
        if row in fallback:
            encoded = list(fallback[row])
            if eos_id >= 0:
                encoded.append(eos_id)
            if encoded:
                rows.append(np.asarray(encoded, dtype=np.int32))
                continue
        elif counts[row]:
            rows.append(values[bounds[row] : bounds[row + 1]])
            continue
        rows.append(_REJECTION_IDS if preserve_rejections else _REJECTION_IDS[:0])
        rejected.append(row)
    if sum(len(row) for row in rows) > np.iinfo(np.int32).max:
        raise OverflowError("Flat tokenization batch exceeds Arrow list offsets")
    rebuilt_offsets = np.zeros(len(rows) + 1, dtype=np.int32)
    np.cumsum([len(row) for row in rows], out=rebuilt_offsets[1:])
    return rebuilt_offsets, np.concatenate(rows) if rows else np.zeros(0, dtype=np.int32), rejected


def _encode_batch(
    flat: FlatWorker,
    tokenizer: PreTrainedTokenizerFast,
    hf_lock: LockType,
    array: pa.Array,
    start: int,
    count: int,
    eos_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    bounds, values, rejected = encode_text_batch(
        flat, tokenizer, array, start, count, eos_id, preserve_rejections=False, hf_lock=hf_lock
    )
    if rejected:
        keep = np.ones(count, dtype=bool)
        keep[rejected] = False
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
