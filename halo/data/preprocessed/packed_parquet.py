"""Stream a local Parquet bake through native text encoding and ordered BFD packing."""

import functools
import logging
import os
import threading
import uuid
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import chain, islice

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset
from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import PACK_BATCH_ROWS, resolve_map_num_proc
from halo.data.preprocessed.inproc_tokenize import build_verified_flat_encoder, encode_text_batch
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.native_packed_bpe import compile_packed_bpe
from halo.data.preprocessed.tokenization import report_bake_rejections
from halo.data.sources.paths import data_file_builder, parse_dataset_source
from halo.data.vlm_detection import VLM_IMAGE_COLUMNS
from halo.runtime.ranks import get_global_rank

logger = logging.getLogger(__name__)

type EncodedBatch = tuple[np.ndarray, np.ndarray, list[int]]
type DocumentSpan = tuple[np.ndarray, np.ndarray, int, int]


def open_packed_parquet(path: str, config: PreprocessingConfig, test_size: float | None) -> pq.ParquetFile | None:
    """Open an eligible one-split source; leave other inputs and their refusals to the regular loader."""
    if (
        config.mode != "text"
        or config.is_vlm
        or not config.pack_sequences
        or config.packing_strategy != "bfd"
        or config.tokenizer_backend != "hf"
        or config.train_on_completions_only
        or config.num_shards != 1
        or not 0 < config.max_length <= np.iinfo(np.int32).max
        or test_size
    ):
        return None
    source_type, _, local = parse_dataset_source(path)
    if source_type != "local" or data_file_builder(local) != "parquet" or not os.path.isfile(local):
        return None
    try:
        source = pq.ParquetFile(local)
        schema = source.schema_arrow
    except (OSError, pa.ArrowInvalid):
        return None
    index = schema.get_field_index(config.text_field)
    if (
        index == -1
        or len(set(schema.names)) != len(schema.names)
        or (schema.metadata and b"huggingface" in schema.metadata)
        or set(schema.names).intersection(VLM_IMAGE_COLUMNS)
        or not source.metadata.num_rows
        or not (pa.types.is_string(schema[index].type) or pa.types.is_large_string(schema[index].type))
    ):
        source.close()
        return None
    return source


def _ordered_encode(
    batches: Iterable[pa.Array],
    encode: Callable[[pa.Array], EncodedBatch],
    pool: ThreadPoolExecutor,
    pending_limit: int,
) -> Iterator[EncodedBatch]:
    pending = deque()
    for batch in batches:
        pending.append(pool.submit(encode, batch))
        if len(pending) == pending_limit:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def _packed_group(pack: Callable, spans: list[DocumentSpan], count: int, max_length: int) -> pa.Table:
    offsets, ids, length_offsets, lengths = pack(spans, max_length, count)

    def list_column(bounds: bytes, values: bytes) -> pa.ListArray:
        int32 = pa.int32()
        offsets = pa.Array.from_buffers(int32, len(bounds) // 4, [None, pa.py_buffer(bounds)])
        data = pa.Array.from_buffers(int32, len(values) // 4, [None, pa.py_buffer(values)])
        return pa.ListArray.from_arrays(offsets, data)

    return pa.table({"input_ids": list_column(offsets, ids), "seq_lengths": list_column(length_offsets, lengths)})


def _stream_groups(
    parts: Iterable[EncodedBatch],
    pack: Callable,
    pool: ThreadPoolExecutor,
    pending_limit: int,
    source_rows: int,
    config: PreprocessingConfig,
) -> list[pa.Table]:
    rank = get_global_rank()
    operation = f"[packing the train split] Main (rank {rank})"
    pending: deque[Future[pa.Table]] = deque()
    packed = []
    spans = []
    count = seen = kept = 0

    def submit() -> None:
        nonlocal spans, count
        if not packed and not pending:
            logger.info("%s...", operation)
        pending.append(pool.submit(_packed_group, pack, spans, count, config.max_length))
        spans, count = [], 0
        if len(pending) == pending_limit:
            packed.append(pending.popleft().result())

    for offsets, ids, rejected in parts:
        rows = len(offsets) - 1
        if offsets[-1] != len(ids):
            raise ValueError("Flat Parquet tokenization returned inconsistent ids for a batch")
        seen += rows
        live = rows - len(rejected)
        kept += live
        if not live:
            continue
        positions = np.flatnonzero(offsets[1:] > offsets[:-1]) if rejected else None
        first = used = 0
        while used < live:
            take = min(live - used, PACK_BATCH_ROWS - count)
            end = first + take if positions is None else int(positions[used + take - 1]) + 1
            spans.append((offsets, ids, first, end))
            first = end
            used += take
            count += take
            if count == PACK_BATCH_ROWS:
                submit()
    logger.info("[map operation (tokenizing train)] Main (rank %d) completed", rank)
    if seen != source_rows:
        raise ValueError(f"Parquet tokenization returned {seen} rows; the source declares {source_rows}")
    report_bake_rejections(seen, kept, config, "train")
    if count:
        submit()
    packed.extend(future.result() for future in pending)
    logger.info("%s completed", operation)
    return packed


def pack_parquet(
    source: pq.ParquetFile,
    config: PreprocessingConfig,
    load_tokenizer: Callable[[], PreTrainedTokenizerBase],
    scratch_dir: str,
) -> tuple[Dataset | None, PreTrainedTokenizerBase]:
    """Return an order-preserving packed train split and its tokenizer, or decline the native path."""
    rows = source.metadata.num_rows
    workers = max(1, min(resolve_map_num_proc(config.num_proc), (rows + PACK_BATCH_ROWS - 1) // PACK_BATCH_ROWS))
    limit = 2 * workers
    index = source.schema_arrow.get_field_index(config.text_field)
    batches = (batch.column(index) for batch in source.iter_batches(batch_size=PACK_BATCH_ROWS, use_threads=False))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        compiled = pool.submit(compile_packed_bpe, scratch_dir)
        initial = pool.submit(list, islice(batches, limit))
        tokenizer = load_tokenizer()
        module = compiled.result()
        if module is None or not isinstance(tokenizer, PreTrainedTokenizerFast):
            return None, tokenizer
        flat = build_verified_flat_encoder(tokenizer, module)
        if flat is None:
            return None, tokenizer
        logger.info("Using native BPE for packed text from Parquet")
        partition = chain(initial.result(), batches)
        del initial
        eos = tokenizer.eos_token_id if config.append_eos else None
        eos_id = -1 if eos is None else eos
        # Gemma's Hugging Face fallback is not assumed thread-safe; the flat workers are per-thread via the wrapper.
        hf_lock = threading.Lock()
        encode = functools.partial(
            encode_text_batch, flat, tokenizer, eos_id=eos_id, preserve_rejections=False, hf_lock=hf_lock
        )

        def encode_batch(batch: pa.Array) -> EncodedBatch:
            return encode(batch, 0, len(batch))

        logger.info("[map operation (tokenizing train)] Main (rank %d)...", get_global_rank())
        encoded = _ordered_encode(partition, encode_batch, pool, limit)
        packed = _stream_groups(encoded, module.pack_bfd, pool, limit, rows, config)
    return Dataset(pa.concat_tables(packed), fingerprint=uuid.uuid4().hex), tokenizer
