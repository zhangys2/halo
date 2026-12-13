"""The in-process packed-text path: the flat native encode, its rejection rows, and the scratch pack.

Every case is a differential test against the paths it replaces: the forked map's processor, Hugging Face's own
tokenizer, and TRL's cached pack.
"""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, DatasetDict, load_from_disk

from halo.data.pipeline.coordinated_map import (
    coordinated_pack,
    dataset_map_scratch_active,
    scratch_dataset_maps,
)
from halo.data.preprocessed import native_packed_bpe
from halo.data.preprocessed.inproc_tokenize import (
    supports_inproc_tokenization,
    tokenize_packed_text_inproc,
)
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import (
    PrepareDatasetArguments,
    bake,
    run_dataset_preparation,
    warm_native_encoder,
)
from halo.data.preprocessed.tokenization import tokenize_dataset
from tests.cpu.data import test_native_packed_bpe as packed
from tests.cpu.data.test_native_packed_bpe import _o200k_tokenizer


@pytest.fixture
def byte_bpe():
    """The packed-BPE fixture the native parity tests build: a small byte-level BPE with added tokens."""
    return packed.byte_bpe.__wrapped__()


_DOCUMENTS = packed._DOCUMENTS


def _is_text(text: object) -> bool:
    """The processor's own predicate: anything that is not a non-empty string takes the rejection row."""
    return isinstance(text, str) and bool(text)


def _expected(documents: list, tokenizer, *, append_eos: bool) -> tuple[list[list[int]], list[list[int]]]:
    """``(ids, masks)`` per document, a null or empty document taking the ``[0]``/``[0]`` rejection row."""
    encoded = tokenizer(
        [text for text in documents if _is_text(text)],
        add_special_tokens=False,
        truncation=False,
        return_attention_mask=False,
    )["input_ids"]
    if append_eos:
        encoded = [row + [tokenizer.eos_token_id] for row in encoded]
    queue = iter(encoded)
    ids, masks = [], []
    for text in documents:
        if _is_text(text):
            row = next(queue)
            ids.append(row)
            masks.append([1] * len(row))
        else:
            ids.append([0])
            masks.append([0])
    return ids, masks


def _kept(documents: list, tokenizer, *, append_eos: bool) -> tuple[list[list[int]], list[list[int]]]:
    """``(ids, masks)`` of the rows the bake keeps: the rejection rows are dropped by the reject filter."""
    ids, masks = _expected(documents, tokenizer, append_eos=append_eos)
    pairs = [(row, mask) for text, row, mask in zip(documents, ids, masks, strict=True) if _is_text(text)]
    return [row for row, _mask in pairs], [mask for _row, mask in pairs]


def _config(**overrides) -> PreprocessingConfig:
    fields = {
        "model_name_or_path": "fixture",
        "mode": "text",
        "pack_sequences": True,
        "packing_strategy": "bfd",
        "max_length": 64,
        "append_eos": True,
        "num_proc": 2,
    }
    fields.update(overrides)
    return PreprocessingConfig(**fields)


def _rows(offsets: bytes, ids: bytes, count: int) -> list[list[int]]:
    bounds = np.frombuffer(offsets, dtype=np.int32)
    values = np.frombuffer(ids, dtype=np.int32)
    assert len(bounds) == count + 1
    return [values[bounds[row] : bounds[row + 1]].tolist() for row in range(count)]


def test_flat_encode_matches_hugging_face_on_the_adversarial_documents(byte_bpe, tmp_path):
    flat = native_packed_bpe.build_flat_encoder(byte_bpe, scratch_dir=str(tmp_path))
    assert flat is not None
    documents = list(_DOCUMENTS) + ["", "abc aaaaa 12", None, "a bC [TAG]"]
    array = pa.array(documents, type=pa.string())
    for eos_id in (-1, byte_bpe.eos_token_id):
        offsets, ids, declined = flat(array, 0, len(array), eos_id)
        rows = _rows(offsets, ids, len(documents))
        expected, _masks = _expected(documents, byte_bpe, append_eos=eos_id >= 0)
        assert len(set(declined)) == len(declined)
        assert declined, "the over-long documents must be declined"
        for index, text in enumerate(documents):
            if _is_text(text) and index not in declined:
                assert rows[index] == expected[index], f"row {index} ({text!r})"
            else:
                # A null, an empty document, or a row Hugging Face has to encode holds no id of its own here.
                assert rows[index] == []


def test_flat_encode_matches_hugging_face_on_the_o200k_split(byte_bpe, tmp_path):
    """The o200k split (contractions, digit runs of three) matches Hugging Face on the flat path."""
    tokenizer = _o200k_tokenizer(byte_bpe)
    flat = native_packed_bpe.build_flat_encoder(tokenizer, scratch_dir=str(tmp_path))
    assert flat is not None
    documents = list(native_packed_bpe._PROBE) + list(native_packed_bpe._O200K_PROBE) + ["1234", "12 3456", "a'b"]
    array = pa.array(documents, type=pa.string())
    offsets, ids, declined = flat(array, 0, len(array), -1)
    rows = _rows(offsets, ids, len(documents))
    expected = tokenizer(documents, add_special_tokens=False, truncation=False, return_attention_mask=False)[
        "input_ids"
    ]
    assert declined == []
    assert rows == expected


def test_flat_encode_addresses_a_sliced_view(byte_bpe, tmp_path):
    flat = native_packed_bpe.build_flat_encoder(byte_bpe, scratch_dir=str(tmp_path))
    documents = ["abc aaaaa", "12", "ABCDef ghi", "é e\u0301"]
    array = pa.array(documents, type=pa.string())
    for start in (1, 2, 3):
        sliced = array.slice(start, len(array) - start)
        offsets, ids, declined = flat(sliced, 0, len(sliced), -1)
        rows = _rows(offsets, ids, len(sliced))
        expected = byte_bpe(
            documents[start:], add_special_tokens=False, truncation=False, return_attention_mask=False
        )["input_ids"]
        for row, want in zip(rows, expected, strict=True):
            assert row == want
        assert declined == []


def test_flat_encode_reads_rows_from_a_start_offset(byte_bpe, tmp_path):
    flat = native_packed_bpe.build_flat_encoder(byte_bpe, scratch_dir=str(tmp_path))
    documents = ["abc aaaaa", "12", "ABCDef ghi", "é e\u0301"]
    array = pa.array(documents, type=pa.string())
    offsets, ids, declined = flat(array, 2, 2, -1)
    rows = _rows(offsets, ids, 2)
    expected = byte_bpe(documents[2:], add_special_tokens=False, return_attention_mask=False)["input_ids"]
    assert rows == expected
    assert declined == []


@pytest.mark.parametrize("num_proc", [1, 4])
@pytest.mark.parametrize("append_eos", [True, False])
def test_inproc_tokenize_matches_the_forked_map(byte_bpe, tmp_path, num_proc, append_eos):
    documents = list(_DOCUMENTS) + ["abc aaaaa 12", None, "a bC [TAG]"] * 24
    dataset = Dataset.from_dict({"text": documents})
    config = _config(num_proc=num_proc, append_eos=append_eos)
    ids, masks = _kept(documents, byte_bpe, append_eos=append_eos)
    with scratch_dataset_maps(str(tmp_path / "bake")):
        assert dataset_map_scratch_active()
        warm_native_encoder(byte_bpe, config)
        tokenized = tokenize_dataset(dataset, byte_bpe, config)
    assert tokenized[:] == {"input_ids": ids, "attention_mask": masks}
    schema = tokenized.data.schema
    assert schema.field("input_ids").type == pa.list_(pa.int32())
    assert schema.field("attention_mask").type == pa.list_(pa.int64())


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split"])
def test_inproc_pack_matches_the_cached_pack(byte_bpe, tmp_path, strategy):
    documents = list(_DOCUMENTS) + ["abc aaaaa 12", None, "a bC [TAG]"] * 24
    dataset = Dataset.from_dict({"text": documents})
    config = _config(packing_strategy=strategy)
    ids, _masks = _kept(documents, byte_bpe, append_eos=True)
    oracle = Dataset(pa.table({"input_ids": pa.array(ids, pa.list_(pa.int32()))}))
    with scratch_dataset_maps(str(tmp_path / f"bake-{strategy}")):
        warm_native_encoder(byte_bpe, config)
        tokenized = tokenize_dataset(dataset, byte_bpe, config)
        packed = coordinated_pack(tokenized, seq_length=64, strategy=strategy, split="train", num_proc=2)
        expected = coordinated_pack(oracle, seq_length=64, strategy=strategy, split="oracle", num_proc=1)
    assert packed[:] == expected[:]
    assert packed.column_names == expected.column_names


def test_inproc_tokenize_returns_none_off_the_ephemeral_bake(byte_bpe, tmp_path):
    dataset = Dataset.from_dict({"text": ["abc aaaaa", "12"]})
    config = _config()
    assert not dataset_map_scratch_active()
    assert not supports_inproc_tokenization(dataset, byte_bpe, config)
    assert tokenize_packed_text_inproc(dataset, byte_bpe, config, "train", scratch_dir=str(tmp_path)) is None


def test_inproc_tokenize_falls_back_to_the_map_without_a_compiler(byte_bpe, tmp_path, monkeypatch):
    monkeypatch.setattr(native_packed_bpe.shutil, "which", lambda _name: None)
    documents = ["abc aaaaa", "12", "😀 e\u0301 42", None, ""]
    dataset = Dataset.from_dict({"text": documents})
    config = _config()
    ids, masks = _kept(documents, byte_bpe, append_eos=True)
    with scratch_dataset_maps(str(tmp_path / "bake")):
        warm_native_encoder(byte_bpe, config)
        assert tokenize_packed_text_inproc(dataset, byte_bpe, config, "train", scratch_dir=str(tmp_path)) is None
        tokenized = tokenize_dataset(dataset, byte_bpe, config)
    assert tokenized[:] == {"input_ids": ids, "attention_mask": masks}


def test_inproc_tokenize_keeps_hugging_face_for_a_declined_row(byte_bpe, tmp_path):
    documents = ["abc aaaaa", "a" * 4097, "12"]
    dataset = Dataset.from_dict({"text": documents})
    config = _config()
    ids, masks = _kept(documents, byte_bpe, append_eos=True)
    with scratch_dataset_maps(str(tmp_path / "bake")):
        warm_native_encoder(byte_bpe, config)
        tokenized = tokenize_dataset(dataset, byte_bpe, config)
    assert tokenized["input_ids"] == ids
    assert tokenized["attention_mask"] == masks
    assert ids[1] != [0]


def test_bake_writes_the_same_rows_with_the_in_process_path(byte_bpe, tmp_path):
    documents = list(_DOCUMENTS) + ["abc aaaaa 12", None, "a bC [TAG]"] * 12
    dataset = Dataset.from_dict({"text": documents})
    config = _config(num_proc=4)
    ids, _masks = _kept(documents, byte_bpe, append_eos=True)
    oracle = Dataset(pa.table({"input_ids": pa.array(ids, pa.list_(pa.int32()))}))
    with scratch_dataset_maps(str(tmp_path / "oracle-bake")):
        expected = coordinated_pack(oracle, seq_length=64, strategy="bfd", split="oracle", num_proc=1)
    output, scratch = tmp_path / "packed", tmp_path / "tool"
    bake(DatasetDict(train=dataset), byte_bpe, config, str(output), str(scratch))
    packed = load_from_disk(output)["train"]
    assert packed[:] == expected[:]
    assert not scratch.exists()


@pytest.fixture
def packed_model(byte_bpe, tmp_path):
    model = tmp_path / "model"
    byte_bpe.save_pretrained(model)
    (model / "config.json").write_text('{"model_type":"qwen3"}')
    return model


@pytest.mark.parametrize(
    ("num_proc", "split_special_tokens", "has_compiler"),
    [(1, False, True), (1, True, True), (4, False, True), (4, True, True), (4, False, False)],
)
def test_parquet_bake_keeps_bfd_groups_after_rejections(
    byte_bpe, packed_model, tmp_path, monkeypatch, caplog, num_proc, split_special_tokens, has_compiler
):
    byte_bpe.split_special_tokens = split_special_tokens
    byte_bpe.init_kwargs["split_special_tokens"] = split_special_tokens
    byte_bpe.save_pretrained(packed_model)
    if not has_compiler:
        which = native_packed_bpe.shutil.which
        monkeypatch.setattr(native_packed_bpe.shutil, "which", lambda name: None if name == "gcc" else which(name))
    pattern = ["abc", "12", "😀 e\u0301", "a bC [TAG]", "x<eos>y", None, "", "b" * 141]
    documents = [None] + pattern * 180 + ["abcd " * 800, "", "12"] + pattern * 140
    source = tmp_path / "docs.parquet"
    pq.write_table(pa.table({"body": pa.array(documents, type=pa.large_string())}), source, row_group_size=257)
    config = _config(model_name_or_path=str(packed_model), text_field="body", max_length=31, num_proc=num_proc)
    ids, _ = _kept(documents, byte_bpe, append_eos=True)
    oracle = Dataset(pa.table({"input_ids": pa.array(ids, pa.list_(pa.int32()))}))
    with scratch_dataset_maps(str(tmp_path / "oracle")):
        expected = coordinated_pack(oracle, seq_length=31, strategy="bfd", split="oracle", num_proc=1)
    output = tmp_path / "packed"
    with caplog.at_level("INFO", logger="halo.data.preprocessed.packed_parquet"):
        run_dataset_preparation(PrepareDatasetArguments(str(source), str(output)), config)
    assert ("Using native byte-level BPE for packed text from Parquet" in caplog.text) is has_compiler
    result = load_from_disk(output)["train"]
    assert result.features == expected.features
    assert result[:] == expected[:]


def test_parquet_bake_does_not_publish_when_every_document_is_rejected(packed_model, tmp_path):
    source = tmp_path / "docs.parquet"
    pq.write_table(pa.table({"text": pa.array([None, "", None], pa.string())}), source, row_group_size=2)
    output = tmp_path / "packed"
    config = _config(model_name_or_path=str(packed_model), num_proc=4)
    with pytest.raises(ValueError, match=r"Every example in the 'train' split was dropped during tokenization"):
        run_dataset_preparation(PrepareDatasetArguments(str(source), str(output)), config)
    assert not output.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
