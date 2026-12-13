"""Packed SentencePiece parity for the in-process bake."""

import logging
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import Replace
from tokenizers.pre_tokenizers import Split
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import coordinated_pack, scratch_dataset_maps
from halo.data.preprocessed import native_packed_bpe
from halo.data.preprocessed.inproc_tokenize import try_tokenize_packed_text
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, run_dataset_preparation
from halo.data.preprocessed.tokenization import tokenize_dataset


def _sentencepiece_tokenizer():
    pieces = ["<unk>", "<eos>", "a", "b", "▁", "aa", "aaa", "ab", "▁a", "▁▁"]
    pieces.extend(f"<0x{byte:02X}>" for byte in range(256))
    backend = Tokenizer(
        BPE(
            {piece: index for index, piece in enumerate(pieces)},
            [("aa", "a"), ("a", "a"), ("▁", "a"), ("▁", "▁")],
            unk_token="<unk>",
            fuse_unk=True,
            byte_fallback=True,
        )
    )
    backend.normalizer = Replace(" ", "▁")
    backend.pre_tokenizer = Split(" ", "merged_with_previous")
    backend.post_processor = TemplateProcessing(single="$A", pair="$A $B:1")
    backend.add_special_tokens(
        [AddedToken(literal, normalized=False, special=True) for literal in ("<unk>", "<eos>", "[ADDED]")]
    )
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>", unk_token="<unk>")


def _config(num_proc, *, max_length=64, strategy="bfd"):
    return PreprocessingConfig(
        model_name_or_path="fixture",
        mode="text",
        pack_sequences=True,
        append_eos=True,
        max_length=max_length,
        packing_strategy=strategy,
        num_proc=num_proc,
    )


def _pack(tokenized, config):
    return coordinated_pack(tokenized, config.max_length, strategy=config.packing_strategy, num_proc=config.num_proc)


def _packed_model(tmp_path, tokenizer):
    model = tmp_path / "model"
    tokenizer.save_pretrained(model)
    (model / "config.json").write_text('{"model_type":"qwen3"}')
    return model


@pytest.mark.parametrize("num_proc", [1, 4])
@pytest.mark.parametrize("arrow_type", [pa.string(), pa.large_string()])
def test_inproc_matches_legacy_on_sliced_arrow_rows(tmp_path, num_proc, arrow_type):
    tokenizer = _sentencepiece_tokenizer()
    texts = ["", "aaaa", "ab", "a\u0301", "é", "\U0010ffff", None, "<eos>", "x<eos>y", "x[ADDED]y", "<unk>"]
    array = pa.array(["discard", *texts, "discard"], type=arrow_type).slice(1, len(texts))
    dataset = Dataset(pa.Table.from_arrays([array], names=["text"]))
    config = _config(num_proc)

    expected = tokenize_dataset(dataset, tokenizer, config)
    with scratch_dataset_maps(str(tmp_path / "maps")):
        actual = try_tokenize_packed_text(dataset, tokenizer, config, "train", scratch_dir=str(tmp_path))

    assert actual is not None
    assert actual.with_format("arrow")[:].equals(expected.with_format("arrow")[:])
    assert actual[-1] == {"input_ids": [0, tokenizer.eos_token_id], "attention_mask": [1, 1]}


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
def test_inproc_matches_random_packing_across_batch_boundary(tmp_path, strategy):
    tokenizer = _sentencepiece_tokenizer()
    rng = random.Random(20261213)
    alphabet = ("a", "b", " ", "é", "\U0001f9ed", "\x00", "<eos>")
    texts = ["".join(rng.choices(alphabet, k=rng.randrange(0, 150))) for _ in range(2077)]
    dataset = Dataset.from_dict({"text": texts})
    config = _config(4, max_length=48, strategy=strategy)

    expected = _pack(tokenize_dataset(dataset, tokenizer, config), config)
    with scratch_dataset_maps(str(tmp_path / "maps")):
        actual = try_tokenize_packed_text(dataset, tokenizer, config, "train", scratch_dir=str(tmp_path))
        assert actual is not None
        packed = _pack(actual, config)

    assert packed[:] == expected[:]


def test_inproc_preserves_indexed_and_no_compiler_fallback(tmp_path, monkeypatch):
    tokenizer = _sentencepiece_tokenizer()
    dataset = Dataset.from_dict({"text": ["a", "ab", "é"]})
    indexed = dataset.select([2, 0])
    config = _config(1)

    expected = tokenize_dataset(indexed, tokenizer, config)
    with scratch_dataset_maps(str(tmp_path / "maps")):
        assert try_tokenize_packed_text(indexed, tokenizer, config, "train", scratch_dir=str(tmp_path)) is None
        monkeypatch.setattr(native_packed_bpe.shutil, "which", lambda _name: None)
        assert try_tokenize_packed_text(dataset, tokenizer, config, "train", scratch_dir=str(tmp_path)) is None
        assert tokenize_dataset(indexed, tokenizer, config)[:] == expected[:]


def test_inproc_rejects_all_empty_text_at_the_same_boundary(tmp_path):
    tokenizer = _sentencepiece_tokenizer()
    dataset = Dataset.from_dict({"text": [None, ""]})
    config = _config(1)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped") as legacy:
        tokenize_dataset(dataset, tokenizer, config)
    with scratch_dataset_maps(str(tmp_path / "maps")):
        with pytest.raises(ValueError, match="Every example in the 'train' split was dropped") as candidate:
            tokenize_dataset(dataset, tokenizer, config)
    assert str(legacy.value) == str(candidate.value)


def test_inproc_declines_non_packed_and_multi_rank_requests(tmp_path, monkeypatch):
    tokenizer = _sentencepiece_tokenizer()
    dataset = Dataset.from_dict({"text": ["a"]})
    unpacked = _config(1)
    unpacked.pack_sequences = False
    with scratch_dataset_maps(str(tmp_path / "maps")):
        assert try_tokenize_packed_text(dataset, tokenizer, unpacked, "train", scratch_dir=str(tmp_path)) is None
        monkeypatch.setenv("WORLD_SIZE", "2")
        assert try_tokenize_packed_text(dataset, tokenizer, _config(1), "train", scratch_dir=str(tmp_path)) is None


@pytest.mark.parametrize(("num_proc", "has_compiler"), [(1, True), (4, True), (4, False), (-1, True)])
def test_parquet_bake_keeps_bfd_groups_after_rejections(tmp_path, monkeypatch, caplog, num_proc, has_compiler):
    tokenizer = _sentencepiece_tokenizer()
    model = _packed_model(tmp_path, tokenizer)
    if not has_compiler:
        which = native_packed_bpe.shutil.which
        monkeypatch.setattr(native_packed_bpe.shutil, "which", lambda name: None if name == "gcc" else which(name))
    pattern = [
        "aaaa",
        "ab",
        "a\u0301",
        "é",
        "\U0010ffff",
        "a b aaa",
        "<eos>",
        "x<eos>y",
        "x[ADDED]y",
        "<unk>",
        None,
        "",
    ]
    documents = [None] + pattern * 180 + ["a" * 4000, "", "ab"] + pattern * 140
    source = tmp_path / "docs.parquet"
    pq.write_table(pa.table({"text": pa.array(documents, type=pa.large_string())}), source, row_group_size=257)
    config = PreprocessingConfig(
        model_name_or_path=str(model),
        mode="text",
        pack_sequences=True,
        append_eos=True,
        max_length=31,
        packing_strategy="bfd",
        num_proc=num_proc,
    )
    oracle = coordinated_pack(
        tokenize_dataset(Dataset.from_dict({"text": documents}), tokenizer, _config(1, max_length=31)),
        seq_length=31,
        strategy="bfd",
        split="oracle",
        num_proc=1,
    )
    output = tmp_path / "packed"
    with caplog.at_level(logging.INFO, logger="halo.data.preprocessed.packed_parquet"):
        run_dataset_preparation(PrepareDatasetArguments(str(source), str(output)), config)
    # The fused path must actually run when a compiler is present, not silently decline to the regular bake.
    assert ("Using native BPE for packed text from Parquet" in caplog.text) is has_compiler
    result = load_from_disk(output)["train"]
    assert result.features == oracle.features
    assert result[:] == oracle[:]


def test_parquet_bake_does_not_publish_when_every_document_is_rejected(tmp_path):
    tokenizer = _sentencepiece_tokenizer()
    model = _packed_model(tmp_path, tokenizer)
    source = tmp_path / "docs.parquet"
    pq.write_table(pa.table({"text": pa.array([None, "", None], pa.string())}), source, row_group_size=2)
    output = tmp_path / "packed"
    config = PreprocessingConfig(
        model_name_or_path=str(model),
        mode="text",
        pack_sequences=True,
        append_eos=True,
        max_length=31,
        packing_strategy="bfd",
        num_proc=4,
    )
    with pytest.raises(ValueError, match=r"Every example in the 'train' split was dropped during tokenization"):
        run_dataset_preparation(PrepareDatasetArguments(str(source), str(output)), config)
    assert not output.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
