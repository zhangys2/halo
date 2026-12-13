"""Packed raw-text parity with Hugging Face BPE."""

import copy
import itertools
import os
import shutil
import struct
import subprocess
import sysconfig
import textwrap
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pytest
from datasets import Dataset, DatasetDict, load_from_disk
from tokenizers import AddedToken, Regex, Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import NFKC, Replace
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
from tokenizers.processors import ByteLevel as ByteLevelProcessor
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import coordinated_pack, scratch_dataset_maps
from halo.data.preprocessed import native_packed_bpe, tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.native_packed_bpe import encode_packed_bpe, prepare_packed_bpe, warm_packed_bpe
from halo.data.preprocessed.prepare_dataset_tool import bake, warm_native_encoder
from halo.data.preprocessed.tokenization import tokenize_dataset

_DECODER_PROBE = textwrap.dedent(
    """
    #define PY_SSIZE_T_CLEAN
    #include <Python.h>
    #include "{source}"
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>

    static unsigned char classes[0x110000];
    static int failed;

    static void check(const char *bytes, size_t length, int want_ok, unsigned char want_flags) {{
        Bpe bpe;
        Character c;
        unsigned char *buffer = malloc(length ? length : 1);
        memset(&bpe, 0, sizeof(bpe));
        bpe.classes = classes;
        memcpy(buffer, bytes, length);
        int status = read_character(&bpe, buffer, buffer + length, &c);
        if (want_ok ? (status || c.end != buffer + length || c.flags != want_flags) : !status) {{
            fprintf(stderr, "decoder case failed: length %zu, wanted %s\\n", length, want_ok ? "accepted" : "declined");
            failed = 1;
        }}
        free(buffer);
    }}

    static void check_added(const Bpe *bpe, const char *bytes, size_t length, int expect) {{
        unsigned char *buffer = malloc(length ? length : 1);
        memcpy(buffer, bytes, length);
        if (contains_added_token(bpe, buffer, buffer + length) != expect) {{
            fprintf(stderr, "added token case failed: length %zu, wanted %s\\n", length, expect ? "hit" : "miss");
            failed = 1;
        }}
        free(buffer);
    }}

    int main(void) {{
        classes['A'] = 0x01;
        classes['a'] = 0x02;
        classes[0xE9] = 0x04;
        classes[0x1100] = 0x04;
        classes[0x1F600] = 0x07;
        check("A", 1, 1, 0x01);
        check("a", 1, 1, 0x02);
        check("\\xC3\\xA9", 2, 1, 0x04);
        check("\\xE1\\x84\\x80", 3, 1, 0x04);
        check("\\xF0\\x9F\\x98\\x80", 4, 1, 0x07);
        check("\\xC3", 1, 0, 0);
        check("\\xE1\\x84", 2, 0, 0);
        check("\\xF0\\x9F\\x98", 3, 0, 0);
        check("\\xC3\\x41", 2, 0, 0);
        check("\\x80", 1, 0, 0);
        check("\\xBF", 1, 0, 0);
        check("\\xC0\\xAF", 2, 0, 0);
        check("\\xC1\\xBF", 2, 0, 0);
        check("\\xE0\\x80\\x80", 3, 0, 0);
        check("\\xED\\xA0\\x80", 3, 0, 0);
        check("\\xF0\\x80\\x80\\x80", 4, 0, 0);
        check("\\xF4\\x90\\x80\\x80", 4, 0, 0);
        check("\\xF5\\x80\\x80\\x80", 4, 0, 0);
        check("\\xFF", 1, 0, 0);
        static const uint32_t offsets[] = {{0, 2, 5, 8}};
        static const unsigned char tokens[] = "Q\\0[AB[AX";
        Bpe bpe = {{.added_offsets = (const unsigned char *)offsets, .added_tokens = tokens}};
        if (index_added_tokens(&bpe, 3, sizeof(tokens) - 1) != 0)
            return 1;
        check_added(&bpe, "", 0, 0);
        check_added(&bpe, "[", 1, 0);
        check_added(&bpe, "[A", 2, 0);
        check_added(&bpe, "[AA", 3, 0);
        check_added(&bpe, "[AB", 3, 1);
        check_added(&bpe, "x[AX", 4, 1);
        check_added(&bpe, "Q", 1, 0);
        check_added(&bpe, "Q\\0", 2, 1);
        return failed;
    }}
    """
)

_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_O200K_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_SPLITTER_PROBE = textwrap.dedent(
    """
    #define PY_SSIZE_T_CLEAN
    #include <Python.h>
    #include "{source}"
    #include <stdio.h>
    #include <stdlib.h>

    int main(int argc, char **argv) {{
        if (argc != 2)
            return 2;
        FILE *classes_file = fopen(argv[1], "rb");
        if (!classes_file)
            return 3;
        unsigned char *classes = malloc(0x110000);
        if (!classes || fread(classes, 1, 0x110000, classes_file) != 0x110000)
            return 4;
        fclose(classes_file);
        Bpe bpe = {{.classes = classes, .profile = O200K}};
        uint32_t length;
        while (fread(&length, sizeof(length), 1, stdin) == 1) {{
            unsigned char *text = malloc(length ? length : 1);
            if (!text || fread(text, 1, length, stdin) != length)
                return 5;
            const unsigned char *limit = text + length;
            for (const unsigned char *start = text; start < limit;) {{
                const unsigned char *end = split_end(&bpe, start, limit);
                if (!end || end <= start)
                    return 6;
                printf("%td ", end - text);
                start = end;
            }}
            putchar('\\n');
            free(text);
        }}
        free(classes);
        return ferror(stdin) ? 7 : 0;
    }}
    """
)
_DOCUMENTS = (
    None,
    "",
    "  ",
    "abc aaaaa aaaaab",
    "\tABCDef ghI 46 १२\r\n//\n😀",
    "e\u0301 é ǅéf Ⅻ\u00a0一𐐀𐐨",
    "x<eos>y [TAG]z<eos>",
    "x☃TAGy",
    "\x00a \x01ÀZ\u2003𓀀𐐀😀\r\n",
    "a" * 4097,
    "abc aaaaa\r\n" * 1024,
)


@pytest.fixture
def byte_bpe():
    vocab = {token: index for index, token in enumerate(sorted(ByteLevel.alphabet()))}
    vocab.update({token: len(vocab) + index for index, token in enumerate(("aa", "aaa", "ab", "abc"))})
    backend = Tokenizer(BPE(vocab, [("aa", "a"), ("a", "a"), ("a", "b")], ignore_merges=True))
    backend.pre_tokenizer = Sequence([Split(Regex(_PATTERN), "isolated"), ByteLevel(False, use_regex=False)])
    backend.post_processor = ByteLevelProcessor()
    backend.add_special_tokens(
        [AddedToken(token, normalized=False, special=True) for token in ("<eos>", "[TAG]", "☃TAG")]
    )
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>")


def _sentencepiece_tokenizer(*, missing_byte=False):
    pieces = ["<unk>", "<eos>", "a", "b", "▁", "aa", "aaa", "ab", "▁a", "▁▁", "<0xF4><0x8F>"]
    pieces.extend(f"<0x{byte:02X}>" for byte in range(256) if not (missing_byte and byte == 0xF4))
    merges = [("aa", "a"), ("a", "a"), ("▁", "a"), ("▁", "▁")]
    if not missing_byte:
        merges.append(("<0xF4>", "<0x8F>"))
    backend = Tokenizer(
        BPE(
            {piece: idx for idx, piece in enumerate(pieces)},
            merges,
            unk_token="<unk>",
            fuse_unk=True,
            byte_fallback=True,
        )
    )
    backend.normalizer = Replace(" ", "▁")
    backend.pre_tokenizer = Split(" ", "merged_with_previous")
    backend.post_processor = TemplateProcessing(single="$A", pair="$A $B:1")
    backend.add_special_tokens([AddedToken("<eos>", normalized=False, special=True)])
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>")


@pytest.mark.parametrize("split_special", [False, True])
def test_sentencepiece_packed_bpe_matches_hf(split_special, tmp_path):
    tokenizer = _sentencepiece_tokenizer()
    tokenizer.split_special_tokens = split_special
    texts = ["", "ab", "aaaaa", "  ▁a", "a\x00\U0010ffff\U0010fffeé", "a" * 65537, "x<eos>y"]
    expected = tokenizer(texts, add_special_tokens=False)["input_ids"]

    with prepare_packed_bpe(tokenizer, scratch_dir=str(tmp_path), num_proc=2) as native:
        assert native is not None
        ids, declined = native(texts)
        assert declined == [6]
        assert ids[:-1] == expected[:-1]
        assert encode_packed_bpe(texts) == expected


@pytest.mark.parametrize("unsupported", ["normalizer", "missing_byte"])
def test_sentencepiece_refuses_an_unmatched_profile(unsupported, tmp_path):
    tokenizer = _sentencepiece_tokenizer(missing_byte=unsupported == "missing_byte")
    if unsupported == "normalizer":
        tokenizer.backend_tokenizer.normalizer = Replace(" ", "_")
    texts = ["a ▁a", "\U0010ffff\U0010fffe a"]
    expected = tokenizer(texts, add_special_tokens=False)["input_ids"]

    with prepare_packed_bpe(tokenizer, scratch_dir=str(tmp_path), num_proc=1) as native:
        assert native is None
        assert encode_packed_bpe(texts, tokenizer=tokenizer) == expected


def _o200k_tokenizer(tokenizer, *, template=False):
    tokenizer.backend_tokenizer.pre_tokenizer = Sequence(
        [Split(Regex(_O200K_PATTERN), "isolated"), ByteLevel(False, use_regex=False)]
    )
    if template:
        bos = "<|begin_of_text|>"
        tokenizer.backend_tokenizer.add_special_tokens([AddedToken(bos, normalized=False, special=True)])
        tokenizer.backend_tokenizer.post_processor = TemplateProcessing(
            single=f"{bos} $A",
            pair=f"{bos} $A $B",
            special_tokens=[(bos, tokenizer.convert_tokens_to_ids(bos))],
        )
    return tokenizer


def _build_c_probe(tmp_path, name, source_template):
    if shutil.which("gcc") is None or shutil.which("python3-config") is None:
        pytest.skip("the native probe needs gcc and python3-config")
    source = Path(native_packed_bpe.__file__).with_suffix(".c")
    probe = tmp_path / f"{name}.c"
    probe.write_text(source_template.format(source=source))
    link = subprocess.run(
        ["python3-config", "--ldflags", "--embed"], capture_output=True, text=True, check=True
    ).stdout.split()
    executable = tmp_path / name
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-function",
            "-I",
            sysconfig.get_path("include"),
            "-o",
            str(executable),
            str(probe),
            *link,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return executable


def _build_o200k_splitter_probe(tmp_path):
    executable = _build_c_probe(tmp_path, "splitter_probe", _SPLITTER_PROBE)
    classes = tmp_path / "classes.bin"
    classes.write_bytes(native_packed_bpe._unicode_table(o200k=True))
    return executable, classes


def _read_o200k_split_ends(probe, texts):
    executable, classes = probe
    payload = b"".join(struct.pack("=I", len(data)) + data for data in (text.encode() for text in texts))
    actual = subprocess.run([str(executable), str(classes)], input=payload, capture_output=True, check=True).stdout
    return [[int(end) for end in line.split()] for line in actual.splitlines()]


def test_o200k_native_split_ends_match_hf_regex(tmp_path):
    texts = [
        "ABCDef !\r\n//  ",
        "e\u0301ǅéf Ⅻ一𐐀𐐨",
        "a\u0301B \u0301A ǅ\u0301x",
        "a's A'S b't B'T c're C'RE d've E'M e'll E'D",
        "a'\u017f a'\u212a a'\u212a's",
        "1234 १२३४ 𝟙𝟚𝟛𝟜 1²3４",
        "  !!!\r\n//\t",
        "a\u2003\u2003b",
        "👩🏽‍💻!?/x",
    ]
    oracle = Split(Regex(_O200K_PATTERN), "isolated")
    expected = []
    for text in texts:
        pieces = oracle.pre_tokenize_str(text)
        assert "".join(piece for piece, _ in pieces) == text
        expected.append([len(text[:end].encode()) for _, (_, end) in pieces])

    assert _read_o200k_split_ends(_build_o200k_splitter_probe(tmp_path), texts) == expected


def test_o200k_template_admission_omits_bos_without_special_tokens(byte_bpe, tmp_path):
    tokenizer = _o200k_tokenizer(byte_bpe, template=True)
    texts = ["ABCDef 'ſ 1234", "é १२३"]
    expected = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
    with prepare_packed_bpe(tokenizer, scratch_dir=str(tmp_path), num_proc=1) as native:
        assert native is not None
        actual, declined = native(texts)
        assert encode_packed_bpe(texts) == expected
    assert declined == []
    assert actual == expected
    bos = tokenizer.convert_tokens_to_ids("<|begin_of_text|>")
    assert bos not in expected[0]
    assert tokenizer(texts, add_special_tokens=True, truncation=False)["input_ids"][0] == [bos, *expected[0]]


def test_o200k_literal_delegates_to_hf(byte_bpe, tmp_path):
    tokenizer = _o200k_tokenizer(byte_bpe)
    tokenizer.backend_tokenizer.add_special_tokens([AddedToken("<|literal|>", normalized=False, special=True)])
    texts = ["ordinary 're 1234", "left<|literal|>right"]
    expected = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
    with prepare_packed_bpe(tokenizer, scratch_dir=str(tmp_path), num_proc=1) as native:
        assert native is not None
        actual, declined = native(texts)
        assert declined == [1]
        assert actual[0] == expected[0]
        assert encode_packed_bpe(texts) == expected


@pytest.mark.parametrize("unsupported", ["normalizer", "split", "duplicate-sequence"])
def test_o200k_unsupported_serialized_settings_delegate_to_hf(byte_bpe, tmp_path, unsupported):
    tokenizer = _o200k_tokenizer(byte_bpe)
    if unsupported == "normalizer":
        tokenizer.backend_tokenizer.normalizer = NFKC()
    elif unsupported == "duplicate-sequence":
        tokenizer.backend_tokenizer.post_processor = TemplateProcessing(single="$A $A", pair="$A $B")
    else:
        tokenizer.backend_tokenizer.pre_tokenizer = Sequence(
            [Split(Regex(_O200K_PATTERN + "|x"), "isolated"), ByteLevel(False, use_regex=False)]
        )
    texts = ["ordinary 're 1234", "left e\u0301"]
    expected = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
    with prepare_packed_bpe(tokenizer, scratch_dir=str(tmp_path), num_proc=1) as native:
        assert native is None
        assert encode_packed_bpe(texts, tokenizer=tokenizer) == expected


def test_native_unicode_classes_match_hf_across_all_code_points():
    expected = bytearray(0x110000)
    for bit, pattern in enumerate(native_packed_bpe._PROPERTIES):
        splitter = Split(Regex(pattern), "removed", invert=True)
        for low, high in ((0, 0xD800), (0xE000, len(expected))):
            for start in range(low, high, 16384):
                text = "".join(map(chr, range(start, min(start + 16384, high))))
                for _, (first, last) in splitter.pre_tokenize_str(text):
                    for point in range(start + first, start + last):
                        expected[point] |= 1 << bit
    expected[ord("\r")] |= 32
    expected[ord("\n")] |= 32
    expected[ord(" ")] |= 64
    expected[ord("/")] |= 128
    assert native_packed_bpe._unicode_table() == bytes(expected)


def test_warm_packed_bpe_is_reused_once_and_matches_the_built_encoder(byte_bpe, tmp_path, monkeypatch):
    built = []
    original = native_packed_bpe._build_encoders
    monkeypatch.setattr(
        native_packed_bpe, "_build_encoders", lambda *args, **kwargs: built.append(1) or original(*args, **kwargs)
    )
    warm_packed_bpe(byte_bpe, scratch_dir=str(tmp_path), num_proc=1)
    assert len(built) == 1
    with prepare_packed_bpe(byte_bpe, scratch_dir=str(tmp_path), num_proc=1) as native:
        assert native is not None
        assert native(["a b", "abc"])[0] == byte_bpe(["a b", "abc"], add_special_tokens=False)["input_ids"]
    assert len(built) == 1, "the warmed encoder was rebuilt"
    with prepare_packed_bpe(byte_bpe, scratch_dir=str(tmp_path), num_proc=1) as native:
        assert native is not None
    assert len(built) == 2, "a warm is consumed once"


def test_warm_native_encoder_skips_a_config_off_the_packed_text_path(byte_bpe, tmp_path, monkeypatch):
    built = []
    original = native_packed_bpe._build_encoders
    monkeypatch.setattr(
        native_packed_bpe, "_build_encoders", lambda *args, **kwargs: built.append(1) or original(*args, **kwargs)
    )
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    config = SimpleNamespace(mode="text", pack_sequences=False, tokenizer_backend="hf", num_proc=1)
    warm_native_encoder(byte_bpe, config)
    assert not built, "a config that does not pack text built an encoder"
    config.pack_sequences = True
    warm_native_encoder(byte_bpe, config)
    assert len(built) == 1, "the packed-text path did not warm the encoder"


def test_sentencepiece_cut_pairs_are_the_vocabulary_boundaries():
    tokenizer = _sentencepiece_tokenizer()
    supported = native_packed_bpe._supported_state(tokenizer, for_fork=False)
    assert supported is not None and supported[1] == native_packed_bpe._Profile.SENTENCEPIECE
    vocab = supported[0]["model"]["vocab"]
    raw = native_packed_bpe._cut_pairs(vocab)
    assert len(raw) % 8 == 0
    packed = struct.unpack(f"{len(raw) // 4}I", raw)
    table = {(packed[index], packed[index + 1]) for index in range(0, len(packed), 2)}
    symbols = {token: index for token, index in vocab.items() if len(token) == 1}
    held = {
        (symbols[left], symbols[right])
        for token in vocab
        for left, right in zip(token, token[1:], strict=False)
        if left in symbols and right in symbols
    }
    assert table == held
    # The fixture holds exactly the pairs its pieces spell out, so any other boundary is one no token can span.
    assert table == {
        (symbols["a"], symbols["a"]),
        (symbols["a"], symbols["b"]),
        (symbols["▁"], symbols["a"]),
        (symbols["▁"], symbols["▁"]),
    }


def test_sentencepiece_cut_boundary_classes_match_hf(tmp_path):
    tokenizer = _sentencepiece_tokenizer()
    classes = ["a", "b", "▁", " ", "\n", "\t", "\r", "\x00", "\U0010ffff", "é"]
    texts = ["", "a", "b", "▁", " ", "\n"]
    texts += ["".join(pair) for pair in itertools.product(classes, repeat=2)]
    texts += ["".join(triple) for triple in itertools.product(classes, repeat=3)]
    texts += [
        *(character * count for character in ("a", "b", " ", "▁") for count in (1, 2, 3, 4, 17, 128, 129)),
        "▁a" * 9,
        "a▁" * 9,
        "a b",
        "a  b",
        " a",
        "a ",
        "▁▁b",
        "b" * 300 + "▁" + "a" * 300,
        "\U0010ffff\U0010fffe " * 3,
    ]
    expected = tokenizer(texts, add_special_tokens=False)["input_ids"]
    with prepare_packed_bpe(tokenizer, scratch_dir=str(tmp_path), num_proc=1) as native:
        assert native is not None
        ids, declined = native(texts)
        assert not declined
        assert ids == expected


def test_packed_bpe_declines_only_complete_added_tokens(byte_bpe, tmp_path):
    byte_bpe.backend_tokenizer.add_special_tokens(
        [AddedToken(text, normalized=False, special=True) for text in ("[TAG]long", "#", "©", "Q\0")]
    )
    misses = ["[TAX]", "tail[TA", "☃TéAG", "☂TAG", "tail☃TA", "tailQ", "Qà", "x[eos>"]
    hits = ["[TAG] on the left", "x<eos>y", "tail[TAG]", "漢[TAG]long字", "a☃TAGβ", "x#y", "x©y", "tailQ\0"]
    texts = misses + hits
    expected = byte_bpe(texts, add_special_tokens=False, truncation=False)["input_ids"]
    with prepare_packed_bpe(byte_bpe, scratch_dir=str(tmp_path), num_proc=1) as native:
        assert native is not None
        encoded, declined = native(texts)
        assert declined == list(range(len(misses), len(texts)))
        assert encoded[: len(misses)] == expected[: len(misses)]
        assert encode_packed_bpe(texts) == expected


@pytest.mark.parametrize(("split_special_tokens", "num_proc"), [(False, 1), (True, 1), (False, 2)])
def test_packed_bpe_delegates_non_special_added_tokens(byte_bpe, tmp_path, split_special_tokens, num_proc):
    byte_bpe.backend_tokenizer.add_tokens(
        [AddedToken(text, normalized=False, special=False) for text in ("<think>", "[TAG]long", "TAG]longx")]
    )
    byte_bpe.split_special_tokens = split_special_tokens
    misses = ["<thin", "x<Think>y", "[TA", "left TAG]long"]
    hits = ["x<think>y", "[TAG]longx", "xTAG]longxy", "[TAG]"]
    texts = misses + hits
    expected = byte_bpe(texts, add_special_tokens=False, truncation=False)["input_ids"]
    assert byte_bpe.convert_tokens_to_ids("<think>") in expected[len(misses)]
    assert byte_bpe.convert_tokens_to_ids("[TAG]long") in expected[len(misses) + 1]
    assert (expected[-1] == [byte_bpe.convert_tokens_to_ids("[TAG]")]) is not split_special_tokens

    with prepare_packed_bpe(byte_bpe, scratch_dir=str(tmp_path), num_proc=num_proc) as native:
        assert native is not None
        encoded, declined = native(texts)
        assert declined == list(range(len(misses), len(texts)))
        assert encoded[: len(misses)] == expected[: len(misses)]
        assert encode_packed_bpe(texts) == expected


def test_packed_bpe_preserves_special_token_splitting_after_retagging(byte_bpe, tmp_path):
    byte_bpe.backend_tokenizer.add_tokens([AddedToken("[TAG]", normalized=False, special=False)])
    byte_bpe.split_special_tokens = True
    texts = ["x[TAG]y"]
    expected = byte_bpe(texts, add_special_tokens=False)["input_ids"]
    assert byte_bpe.convert_tokens_to_ids("[TAG]") not in expected[0]

    with prepare_packed_bpe(byte_bpe, scratch_dir=str(tmp_path), num_proc=2) as native:
        assert encode_packed_bpe(texts, tokenizer=byte_bpe if native is None else None) == expected


@pytest.mark.parametrize(("append_eos", "strategy"), [(True, "bfd"), (False, "bfd_split"), (True, "wrapped")])
def test_packed_bpe_map_matches_hf_and_packs_the_same_rows(byte_bpe, tmp_path, append_eos, strategy, monkeypatch):
    documents = list(_DOCUMENTS) + ["abc aaaaa 12", None, "a bC [TAG]"] * 687
    dataset = Dataset.from_dict({"text": documents})
    config = PreprocessingConfig(
        model_name_or_path="fixture",
        mode="text",
        pack_sequences=True,
        packing_strategy=strategy,
        max_length=64,
        append_eos=append_eos,
        num_proc=2,
    )
    ids = byte_bpe(
        [text for text in documents if text], add_special_tokens=False, truncation=False, return_attention_mask=False
    )["input_ids"]
    if append_eos:
        ids = [row + [byte_bpe.eos_token_id] for row in ids]
    masks = [[1] * len(row) for row in ids]
    oracle = Dataset(pa.table({"input_ids": pa.array(ids, pa.list_(pa.int32()))}))

    with scratch_dataset_maps(str(tmp_path / "bake")):
        with prepare_packed_bpe(byte_bpe, scratch_dir=str(tmp_path), num_proc=2) as native:
            assert native is not None
            plain = [text for text in documents if text]
            direct, declined = native(plain)
            assert declined and len(declined) < len(plain)
            expected_ids = byte_bpe(plain, add_special_tokens=False)["input_ids"]
            native_rows = set(range(len(plain))) - set(declined)
            assert {plain[index] for index in native_rows} >= set(_DOCUMENTS[2:6])
            assert all(direct[index] == expected_ids[index] for index in native_rows)

            calls = tmp_path / "encode-calls.txt"
            real_encode = tokenization.encode_packed_bpe

            def recording(texts, *, tokenizer=None):
                result = real_encode(texts, tokenizer=tokenizer)
                binding = native_packed_bpe._encoder.get()
                with calls.open("a") as handle:
                    handle.write(
                        f"{os.getpid()} {tokenizer is None} {binding is not None and binding[1] is not None}\n"
                    )
                return result

            with monkeypatch.context() as patch:
                patch.setattr(tokenization, "encode_packed_bpe", recording)
                actual = tokenize_dataset(dataset, byte_bpe, config)
            worker_calls = [line.split() for line in calls.read_text().splitlines()]
            assert worker_calls and all(
                use_native == "True" and bound == "True" for _, use_native, bound in worker_calls
            )
            assert any(int(pid) != os.getpid() for pid, _, _ in worker_calls)
            assert actual[:] == {"input_ids": ids, "attention_mask": masks}
        expected = coordinated_pack(oracle, seq_length=64, strategy=strategy, split="oracle", num_proc=1)
    output, scratch = tmp_path / "packed", tmp_path / "tool"
    bake(DatasetDict(train=dataset), byte_bpe, config, str(output), str(scratch))
    packed = load_from_disk(output)["train"]
    assert packed[:] == expected[:]
    assert not scratch.exists()


@pytest.mark.parametrize("compiler", ["missing", "fails", "bad-scratch", "unsupported", "spawn"])
def test_packed_bpe_falls_back_without_changing_ids(byte_bpe, tmp_path, monkeypatch, compiler, caplog):
    scratch = tmp_path
    if compiler == "missing":
        monkeypatch.setattr(native_packed_bpe.shutil, "which", lambda _name: None)
    elif compiler == "fails":
        executable = tmp_path / "gcc"
        executable.write_text("#!/bin/sh\nexit 1\n")
        executable.chmod(0o700)
        monkeypatch.setattr(native_packed_bpe.shutil, "which", lambda _name: str(executable))
    elif compiler == "bad-scratch":
        scratch = tmp_path / "absent"
    elif compiler == "unsupported":
        byte_bpe.backend_tokenizer.normalizer = NFKC()
    elif compiler == "spawn":
        monkeypatch.setattr(native_packed_bpe.multiprocess, "get_start_method", lambda: "spawn")
    texts = ["𝔄bC <eos>", "abc aaaaa", "é e\u0301"]
    expected = byte_bpe(texts, add_special_tokens=False, truncation=False)["input_ids"]

    with prepare_packed_bpe(byte_bpe, scratch_dir=str(scratch), num_proc=2) as native:
        assert native is None
        assert encode_packed_bpe(texts, tokenizer=byte_bpe) == expected

    assert ("using Hugging Face tokenization" in caplog.text) is (compiler in {"missing", "fails", "bad-scratch"})


def test_packed_map_without_a_compiler_matches_hf(byte_bpe, tmp_path, monkeypatch):
    monkeypatch.setattr(native_packed_bpe.shutil, "which", lambda _name: None)
    texts = ["ABCDef ghi", "😀 e\u0301 42", "x<eos>y"]
    config = PreprocessingConfig(
        model_name_or_path="fixture", mode="text", pack_sequences=True, append_eos=True, num_proc=2
    )
    expected = [row + [byte_bpe.eos_token_id] for row in byte_bpe(texts, add_special_tokens=False)["input_ids"]]

    tokenized = tokenize_dataset(Dataset.from_dict({"text": texts}), byte_bpe, config)

    assert tokenized["input_ids"] == expected
    assert tokenized["attention_mask"] == [[1] * len(ids) for ids in expected]


def test_packed_bpe_runtime_failure_keeps_hf_ids(byte_bpe, tmp_path, monkeypatch, caplog):
    def fail_after_probe(probe):
        if probe == texts:
            raise MemoryError("native buffer exhausted")
        return byte_bpe(probe, add_special_tokens=False)["input_ids"], []

    texts = ["ABCDef", "🧭 e\u0301", "x<eos>y"]
    monkeypatch.setattr(native_packed_bpe, "_build_encoders", lambda *_args: (fail_after_probe, None))
    expected = byte_bpe(texts, add_special_tokens=False)["input_ids"]
    with prepare_packed_bpe(byte_bpe, scratch_dir=str(tmp_path), num_proc=1) as native:
        assert native is not None
        for _ in range(2):
            assert encode_packed_bpe(texts) == expected
    assert caplog.text.count("native buffer exhausted") == 1


def test_packed_bpe_bounds_utf8_and_added_token_reads(tmp_path):
    subprocess.run([str(_build_c_probe(tmp_path, "decoder_probe", _DECODER_PROBE))], check=True)


def test_packed_bpe_lone_surrogate_declines_one_call_and_keeps_native(byte_bpe, tmp_path, monkeypatch):
    def unexpected(*_args, **_kwargs):
        raise AssertionError("a later batch went back to Hugging Face")

    with prepare_packed_bpe(byte_bpe, scratch_dir=str(tmp_path), num_proc=1) as native:
        assert native is not None
        with pytest.raises(TypeError) as oracle:
            byte_bpe(["hello", "\ud800"])
        with pytest.raises(TypeError) as observed:
            encode_packed_bpe(["hello", "\ud800"])
        assert str(observed.value) == str(oracle.value)
        monkeypatch.setattr(native_packed_bpe, "_encode_hf", unexpected)
        expected = byte_bpe(["a later batch"], add_special_tokens=False)["input_ids"]
        assert encode_packed_bpe(["a later batch"]) == expected


def test_forked_packed_map_inherits_a_private_fallback(byte_bpe, tmp_path, monkeypatch):
    texts = ["abc aaaaa", "x<eos>y", "😀 [TAG] z", "short text"] * 64
    expected = byte_bpe(texts, add_special_tokens=False)["input_ids"]
    config = PreprocessingConfig(
        model_name_or_path="fixture", mode="text", pack_sequences=True, append_eos=False, num_proc=2
    )

    reducer = type(byte_bpe).__reduce_ex__
    encode_hf = native_packed_bpe._encode_hf
    parent = os.getpid()
    snapshotting = False

    def snapshot(tokenizer):
        nonlocal snapshotting
        snapshotting = True
        try:
            return copy.deepcopy(tokenizer)
        finally:
            snapshotting = False

    def reject_callback_pickle(self, protocol):
        if not snapshotting:
            raise AssertionError("forked packed map pickled the callback tokenizer")
        return reducer(self, protocol)

    def reject_shared_fallback(tokenizer, texts):
        if os.getpid() != parent and tokenizer is byte_bpe:
            raise AssertionError("forked packed map used the caller's tokenizer")
        return encode_hf(tokenizer, texts)

    monkeypatch.setattr(native_packed_bpe, "copy", SimpleNamespace(deepcopy=snapshot))
    monkeypatch.setattr(type(byte_bpe), "__reduce_ex__", reject_callback_pickle)
    monkeypatch.setattr(native_packed_bpe, "_encode_hf", reject_shared_fallback)
    with scratch_dataset_maps(str(tmp_path / "maps")):
        actual = tokenize_dataset(Dataset.from_dict({"text": texts}), byte_bpe, config)
    assert actual["input_ids"] == expected


def test_packed_map_cache_distinguishes_inherited_tokenizers(byte_bpe, tmp_path, monkeypatch):
    other = copy.deepcopy(byte_bpe)
    byte_bpe.backend_tokenizer.add_special_tokens([AddedToken("[OLD]", normalized=False, special=True)])
    other.backend_tokenizer.add_special_tokens([AddedToken("[NEW]", normalized=False, special=True)])
    texts = ["[NEW]", "ordinary words"] * 64
    config = PreprocessingConfig(
        model_name_or_path="fixture", mode="text", pack_sequences=True, append_eos=False, num_proc=2
    )
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    prepare = tokenization.prepare_packed_bpe

    @contextmanager
    def require_native(*args, **kwargs):
        with prepare(*args, **kwargs) as native:
            assert native is not None
            yield native

    monkeypatch.setattr(tokenization, "prepare_packed_bpe", require_native)
    dataset = Dataset.from_dict({"text": texts})
    expected = other(texts, add_special_tokens=False)["input_ids"]
    stock = tokenize_dataset(dataset, byte_bpe, config)
    assert stock["input_ids"] != expected
    assert tokenize_dataset(dataset, other, config)["input_ids"] == expected

    @wraps(Dataset._map_single)
    def unexpected(*_args, **_kwargs):
        raise AssertionError("map did not reuse the first tokenizer's cache")

    monkeypatch.setattr(Dataset, "_map_single", staticmethod(unexpected))
    assert tokenize_dataset(dataset, byte_bpe, config)["input_ids"] == stock["input_ids"]


def test_packed_map_uses_the_requested_tokenizer_inside_another_bake(byte_bpe, tmp_path):
    other = copy.deepcopy(byte_bpe)
    other.backend_tokenizer.normalizer = NFKC()
    texts = ["𝔄bc", "𝔄bc e\u0301"]
    config = PreprocessingConfig(
        model_name_or_path="fixture", mode="text", pack_sequences=True, append_eos=False, num_proc=1
    )
    expected = other(texts, add_special_tokens=False)["input_ids"]
    assert expected != byte_bpe(texts, add_special_tokens=False)["input_ids"]
    with (
        scratch_dataset_maps(str(tmp_path / "maps")),
        prepare_packed_bpe(byte_bpe, scratch_dir=str(tmp_path), num_proc=1) as native,
    ):
        assert native is not None
        assert tokenize_dataset(Dataset.from_dict({"text": texts}), other, config)["input_ids"] == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
