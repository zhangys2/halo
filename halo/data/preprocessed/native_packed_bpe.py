"""Optional native encoder for Tekken and o200k splits followed by byte-level BPE."""

import contextlib
import copy
import functools
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sysconfig
import tempfile
from array import array
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from pathlib import Path
from types import ModuleType
from typing import Any

import multiprocess
import pyarrow as pa
from tokenizers import PreTokenizedString, Regex
from tokenizers.pre_tokenizers import Split
from transformers import PreTrainedTokenizerFast

from halo.data.preprocessed import unicode_classes

logger = logging.getLogger(__name__)

_LOWER_WORD = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
_UPPER_WORD = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
_SEPARATORS = r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_CONTRACTION = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
_TEKKEN_PATTERN = _LOWER_WORD + "|" + _UPPER_WORD + r"|\p{N}" + _SEPARATORS
_O200K_PATTERN = _LOWER_WORD + _CONTRACTION + "|" + _UPPER_WORD + _CONTRACTION + r"|\p{N}{1,3}" + _SEPARATORS
_BYTE_LEVEL = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}
_MODEL_OPTIONS = {
    "type": "BPE",
    "dropout": None,
    "unk_token": None,
    "continuing_subword_prefix": None,
    "end_of_word_suffix": None,
    "fuse_unk": False,
    "byte_fallback": False,
    "ignore_merges": True,
}
_ADDED_OPTIONS = {"single_word": False, "lstrip": False, "rstrip": False, "normalized": False}
_PROPERTIES = (r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+", r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]+", r"\p{L}+", r"\p{N}+", r"\s+")
_PROBE = (" ABCDef hiJK /!\r\n\r/\t   z", "e\u0301 é ǅ Ⅷ١ 一 𐐀𐐨😀", "\x00a\x01 \u00a0\u2003\n \v")
_O200K_PROBE = ("ABC'S e'ſ we'rE YOU'vE I'M He'Ll we'D x'T x'K ①Ⅲ٢３４",)

type _Encode = Callable[[list[str]], tuple[list[list[int]], list[int]]]
# (Arrow array, first row, row count, eos id or -1) -> (offsets bytes, int32 id bytes, declined rows)
type _FlatEncode = Callable[[Any, int, int, int], tuple[bytes, bytes, list[int]]]

# Fork workers inherit both encoders; a native failure disables only the native one in that worker.
_encoder: ContextVar[tuple[PreTrainedTokenizerFast, _Encode | None] | None] = ContextVar("packed_bpe", default=None)


def _supported_state(tokenizer: PreTrainedTokenizerFast, *, for_fork: bool) -> tuple[dict, bool] | None:
    if type(tokenizer) is not PreTrainedTokenizerFast:
        return None
    state = json.loads(tokenizer.backend_tokenizer.to_str())
    model = state["model"]
    pre_tokenizer = state["pre_tokenizer"]
    for pattern in (_TEKKEN_PATTERN, _O200K_PATTERN):
        split = {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False}
        if pre_tokenizer == {"type": "Sequence", "pretokenizers": [split, _BYTE_LEVEL]}:
            break
    else:
        return None
    o200k = pattern == _O200K_PATTERN
    post_processor = state["post_processor"]
    # With add_special_tokens=False a single-input template must forward A exactly once.
    if (
        post_processor is not None
        and post_processor["type"] != "ByteLevel"
        and not (
            o200k
            and post_processor["type"] == "TemplateProcessing"
            and [piece for piece in post_processor["single"] if "SpecialToken" not in piece]
            == [{"Sequence": {"id": "A", "type_id": 0}}]
        )
    ):
        return None
    # Serialization can lose stale special-token membership on a token retagged as ordinary.
    require_special = for_fork and tokenizer.split_special_tokens
    if (
        state["version"] != "1.0"
        or state["normalizer"] is not None
        or {k: v for k, v in model.items() if k not in ("vocab", "merges")} != _MODEL_OPTIONS
        or any(
            not item["content"]
            or (require_special and not item["special"])
            or {k: v for k, v in item.items() if k not in ("id", "content", "special")} != _ADDED_OPTIONS
            for item in state["added_tokens"]
        )
    ):
        return None
    return state, o200k


def _build_unicode_table(o200k: bool = False) -> bytes:
    """Build the class table from the property regexes the live HF split runs."""
    classes = bytearray(0x110000)
    splitters = [Split(Regex(pattern), "removed", invert=True) for pattern in _PROPERTIES]
    folds = Split(Regex(r"(?i:[strevmld]|re|ve|ll)"), "removed", invert=True) if o200k else None
    for low, high in ((0, 0xD800), (0xE000, len(classes))):
        for start in range(low, high, 16384):
            text = "".join(map(chr, range(start, min(start + 16384, high))))
            for bit, splitter in enumerate(splitters):
                split = PreTokenizedString(text)
                splitter.pre_tokenize(split)
                # The matched characters give the table indices without converting byte offsets to character offsets.
                for matched, _, _ in split.get_splits(offset_type="byte"):
                    for char in matched:
                        classes[ord(char)] |= 1 << bit
            if folds is not None:
                split = PreTokenizedString(text)
                folds.pre_tokenize(split)
                if any(not match.isascii() and match != "ſ" for match, _, _ in split.get_splits(offset_type="byte")):
                    raise ValueError("Native o200k BPE requires the standard contraction case folds")
    classes[ord("\r")] |= 32
    classes[ord("\n")] |= 32
    classes[ord(" ")] |= 64
    classes[ord("/")] |= 128
    return bytes(classes)


def _unicode_table(o200k: bool = False) -> bytes:
    """Get the class table, using the committed copy when the interpreter matches its versions."""
    table = unicode_classes.table()
    return table if table is not None else _build_unicode_table(o200k)


def _vocabulary_tables(model: dict) -> tuple[bytes, bytes, bytes]:
    vocab = model["vocab"]
    if sorted(vocab.values()) != list(range(len(vocab))):
        raise ValueError("Native BPE requires contiguous, unique vocabulary IDs")
    # ByteLevel leaves these Latin-1 bytes visible and maps the other bytes above U+00FF.
    unchanged = {*range(33, 127), *range(161, 173), *range(174, 256)}
    shifted = iter(range(256, 512))
    alphabet = {chr(byte if byte in unchanged else next(shifted)): byte for byte in range(256)}
    if not alphabet.keys() <= vocab.keys():
        raise ValueError("Native BPE requires all byte symbols in the vocabulary")
    by_id = [b""] * len(vocab)
    for token, index in vocab.items():
        try:
            by_id[index] = bytes(alphabet[char] for char in token)
        except KeyError:
            # ByteLevel cannot emit this token outside the added-token matcher.
            continue
    offsets = array("I", [0])
    for token in by_id:
        offsets.append(offsets[-1] + len(token))
    merges = array("I")
    for left, right in model["merges"]:
        merges.extend((vocab[left], vocab[right], vocab[left + right]))
    return offsets.tobytes(), b"".join(by_id), merges.tobytes()


def _added_token_tables(state: dict) -> tuple[bytes, bytes]:
    offsets = array("I", [0])
    literals = []
    # HF can skip special matches, but it cannot extract any added token without its raw literal.
    for token in sorted(item["content"].encode() for item in state["added_tokens"]):
        # A hit on a shorter token already delegates any overlapping match to Hugging Face.
        if not literals or not token.startswith(literals[-1]):
            literals.append(token)
            offsets.append(offsets[-1] + len(token))
    return offsets.tobytes(), b"".join(literals)


def _load_module(compiler: str, scratch_dir: str):
    """Compile the C source in a temp dir and load the extension module from it; the library is unlinked at exit."""
    name = "_halo_packed_bpe"
    with tempfile.TemporaryDirectory(prefix="halo-packed-bpe-", dir=scratch_dir) as directory:
        library = Path(directory) / f"{name}.so"
        subprocess.run(
            [
                compiler,
                "-O3",
                "-std=c11",
                "-shared",
                "-fPIC",
                "-I",
                sysconfig.get_path("include"),
                "-o",
                str(library),
                str(Path(__file__).with_suffix(".c")),
            ],
            capture_output=True,
            check=True,
            env={**os.environ, "TMPDIR": directory},
            timeout=15,
        )
        spec = importlib.util.spec_from_file_location(name, library)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {name}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def _flat_array(encode_flat: Callable, array: pa.Array, start: int, count: int, eos_id: int):
    """Encode ``count`` rows of an Arrow string array from row ``start``, handing the C encoder the array's own buffers
    (no copy, no Python string per row) and the array's base offset so a sliced view addresses the right rows."""
    validity, offsets, values = array.buffers()[:3]
    return encode_flat(
        offsets.address,
        offsets.size,
        values.address,
        values.size,
        validity.address if validity is not None else 0,
        validity.size if validity is not None else 0,
        array.offset + start,
        count,
        pa.types.is_large_string(array.type),
        eos_id,
    )


def _bind_encoders(module: ModuleType, state: dict, o200k: bool) -> tuple[_Encode, _FlatEncode]:
    data = module.build(*_vocabulary_tables(state["model"]), _unicode_table(o200k), *_added_token_tables(state), o200k)
    return functools.partial(module.encode, data), functools.partial(
        _flat_array, functools.partial(module.encode_flat, data)
    )


def _build_encoders(compiler: str, state: dict, scratch_dir: str, o200k: bool) -> tuple[_Encode, _FlatEncode]:
    return _bind_encoders(_load_module(compiler, scratch_dir), state, o200k)


def compile_packed_bpe(scratch_dir: str) -> ModuleType | None:
    """Compile the native code independently of the tokenizer and input; return None if GCC is unavailable."""
    try:
        if compiler := shutil.which("gcc"):
            return _load_module(compiler, scratch_dir)
        logger.warning("Native packed-text BPE unavailable (gcc not found); using the regular bake")
    except (OSError, subprocess.SubprocessError, ImportError) as exc:
        logger.warning("Native packed-text BPE unavailable (%s); using the regular bake", exc)
    return None


def build_compiled_flat_encoder(tokenizer: PreTrainedTokenizerFast, module: ModuleType) -> _FlatEncode | None:
    """Bind the supported live tokenizer to the compiled code, without making a fork-worker copy."""
    try:
        if (profile := _supported_state(tokenizer, for_fork=False)) is not None:
            state, o200k = profile
            _, flat = _bind_encoders(module, state, o200k)
            return flat
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        logger.warning("Flat packed-text BPE unavailable (%s); using the regular bake", exc)
    return None


def _encode_hf(tokenizer: PreTrainedTokenizerFast, texts: list[str]) -> list[list[int]]:
    return tokenizer(texts, add_special_tokens=False, truncation=False, return_attention_mask=False)["input_ids"]


def _build_native(
    tokenizer: PreTrainedTokenizerFast | None, *, scratch_dir: str, num_proc: int
) -> tuple[PreTrainedTokenizerFast | None, _Encode | None, _FlatEncode | None]:
    """Build and check the native encoders, returning the ``(fallback, per-document, flat)`` triple."""
    native = fallback = flat = None
    if tokenizer is not None:
        try:
            if num_proc > 1 and multiprocess.get_start_method() != "fork":
                logger.debug("Native packed-text BPE requires fork workers; using Hugging Face tokenization")
            elif (profile := _supported_state(tokenizer, for_fork=num_proc > 1)) is not None:
                state, o200k = profile
                compiler = shutil.which("gcc")
                if compiler is None:
                    raise FileNotFoundError("gcc not found")
                candidate, flat = _build_encoders(compiler, state, scratch_dir, o200k)
                # A live caller's Rust tokenizer may be locked by another thread when the workers fork.
                probe_tokenizer = copy.deepcopy(tokenizer) if num_proc > 1 else tokenizer
                probe = list(_PROBE)
                if o200k:
                    probe.extend(_O200K_PROBE)
                actual, declined = candidate(probe)
                if declined or actual != _encode_hf(probe_tokenizer, probe):
                    raise ValueError("Native BPE disagrees with Hugging Face on the startup probe")
                native, fallback = candidate, probe_tokenizer
                logger.info("Using native byte-level BPE for packed text")
        except Exception as exc:
            logger.warning("Native packed-text BPE unavailable (%s); using Hugging Face tokenization", exc)
            flat = None
    return fallback, native, flat


# The encoder :func:`warm_packed_bpe` built, consumed once by the matching :func:`prepare_packed_bpe`. The scratch
# dir is not part of the key: the built encoder's shared library is already loaded and outlives its temp dir.
_warmed: tuple[PreTrainedTokenizerFast | None, int, PreTrainedTokenizerFast | None, _Encode | None] | None = None

# The flat encoder from the same build, for the in-process bake; the engine behind it is shared with ``_warmed``.
_flat_warmed: tuple[PreTrainedTokenizerFast | None, _FlatEncode] | None = None


def warm_packed_bpe(tokenizer: PreTrainedTokenizerFast | None, *, scratch_dir: str, num_proc: int) -> None:
    """Build the encoders the next :func:`prepare_packed_bpe` and the in-process bake will use, so a caller can overlap
    the compile with other work."""
    global _warmed, _flat_warmed
    fallback, native, flat = _build_native(tokenizer, scratch_dir=scratch_dir, num_proc=num_proc)
    _warmed = (tokenizer, num_proc, fallback, native)
    _flat_warmed = (tokenizer, flat) if tokenizer is not None and flat is not None else None


def take_flat_encoder(tokenizer: PreTrainedTokenizerFast) -> _FlatEncode | None:
    """The flat encoder :func:`warm_packed_bpe` built for this tokenizer, consumed once; None when it built none."""
    global _flat_warmed
    if _flat_warmed is not None and _flat_warmed[0] is tokenizer:
        flat = _flat_warmed[1]
        _flat_warmed = None
        return flat
    return None


def build_flat_encoder(tokenizer: PreTrainedTokenizerFast, *, scratch_dir: str) -> _FlatEncode | None:
    """Build and check a flat encoder now, for a bake that was not warmed; None when the contract does not hold."""
    try:
        profile = _supported_state(tokenizer, for_fork=False)
        compiler = shutil.which("gcc")
        if profile is None or compiler is None:
            return None
        state, o200k = profile
        _, flat = _build_encoders(compiler, state, scratch_dir, o200k)
        return flat
    except Exception as exc:
        logger.warning("Flat packed-text BPE unavailable (%s)", exc)
        return None


@contextlib.contextmanager
def prepare_packed_bpe(
    tokenizer: PreTrainedTokenizerFast | None, *, scratch_dir: str, num_proc: int
) -> Iterator[_Encode | None]:
    """Compile and check one optional encoder before this map forks its workers; a warmed one for the same tokenizer
    is reused as is."""
    global _warmed
    if _warmed is not None and _warmed[0] is tokenizer and _warmed[1] == num_proc:
        _, _, fallback, native = _warmed
    else:
        fallback, native, _flat = _build_native(tokenizer, scratch_dir=scratch_dir, num_proc=num_proc)
    _warmed = None
    binding = _encoder.set((fallback, native) if fallback is not None else None)
    try:
        yield native
    finally:
        _encoder.reset(binding)


def encode_packed_bpe(texts: list[str], *, tokenizer: PreTrainedTokenizerFast | None = None) -> list[list[int]]:
    """Encode with the prepared encoder, or with HF when given an explicit tokenizer."""
    if tokenizer is not None:
        return _encode_hf(tokenizer, texts)
    binding = _encoder.get()
    if binding is None:
        raise RuntimeError("No inherited packed BPE encoder; run prepare_packed_bpe before forking map workers")
    tokenizer, native = binding
    if native is not None:
        try:
            encoded, declined = native(texts)
        except Exception as exc:
            _encoder.set((tokenizer, None))
            logger.warning("Native packed-text BPE failed (%s); using Hugging Face tokenization", exc)
        else:
            if declined:
                fallback = _encode_hf(tokenizer, [texts[index] for index in declined])
                for index, ids in zip(declined, fallback, strict=True):
                    encoded[index] = ids
            return encoded
    return _encode_hf(tokenizer, texts)
