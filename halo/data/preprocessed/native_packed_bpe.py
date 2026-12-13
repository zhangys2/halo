"""Optional native BPE for packed text with supported byte-level and SentencePiece profiles."""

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
from enum import IntEnum
from pathlib import Path
from types import ModuleType

import multiprocess
import pyarrow as pa
from tokenizers import PreTokenizedString, Regex
from tokenizers.pre_tokenizers import Split
from transformers import GemmaTokenizer, PreTrainedTokenizerFast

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
_SENTENCEPIECE_OPTIONS = _MODEL_OPTIONS | {
    "unk_token": "<unk>",
    "fuse_unk": True,
    "byte_fallback": True,
    "ignore_merges": False,
}
_SPACE_REPLACE = {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
_SPACE_SPLIT = {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False}
_IDENTITY_TEMPLATE = {
    "type": "TemplateProcessing",
    "single": [{"Sequence": {"id": "A", "type_id": 0}}],
    "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
    "special_tokens": {},
}
_ADDED_OPTIONS = {"single_word": False, "lstrip": False, "rstrip": False, "normalized": False}
_PROPERTIES = (r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+", r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]+", r"\p{L}+", r"\p{N}+", r"\s+")
_PROBE = (" ABCDef hiJK /!\r\n\r/\t   z", "e\u0301 é ǅ Ⅷ١ 一 𐐀𐐨😀", "\x00a\x01 \u00a0\u2003\n \v")
_O200K_PROBE = ("ABC'S e'ſ we'rE YOU'vE I'M He'Ll we'D x'T x'K ①Ⅲ٢３４",)
_SENTENCEPIECE_PROBE = (" a aaaaa▁▁b \U0010ffff\U0010fffe",)


class _Profile(IntEnum):
    TEKKEN = 0
    O200K = 1
    SENTENCEPIECE = 2


type _Encode = Callable[[list[str]], tuple[list[list[int]], list[int]]]
type FlatWorker = Callable[[pa.Array, int, int, int], tuple[bytes, bytes, list[int]]]
type _FlatFactory = Callable[[], FlatWorker]
type _BuiltEncoder = tuple[PreTrainedTokenizerFast | None, _Encode | None, _FlatFactory | None]

# Fork workers inherit both encoders; a native failure disables only the native one in that worker.
_encoder: ContextVar[tuple[PreTrainedTokenizerFast, _Encode | None] | None] = ContextVar("packed_bpe", default=None)


def _supported_state(tokenizer: PreTrainedTokenizerFast, *, for_fork: bool) -> tuple[dict, _Profile] | None:
    if type(tokenizer) not in (PreTrainedTokenizerFast, GemmaTokenizer):
        return None
    state = json.loads(tokenizer.backend_tokenizer.to_str())
    model = state["model"]
    options = {k: v for k, v in model.items() if k not in ("vocab", "merges")}
    pre_tokenizer = state["pre_tokenizer"]
    post_processor = state["post_processor"]
    if (
        options == _SENTENCEPIECE_OPTIONS
        and state["normalizer"] == _SPACE_REPLACE
        and pre_tokenizer == _SPACE_SPLIT
        and post_processor == _IDENTITY_TEMPLATE
    ):
        profile = _Profile.SENTENCEPIECE
    elif type(tokenizer) is PreTrainedTokenizerFast and options == _MODEL_OPTIONS and state["normalizer"] is None:
        for pattern in (_TEKKEN_PATTERN, _O200K_PATTERN):
            split = {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False}
            if pre_tokenizer == {"type": "Sequence", "pretokenizers": [split, _BYTE_LEVEL]}:
                break
        else:
            return None
        profile = _Profile.O200K if pattern == _O200K_PATTERN else _Profile.TEKKEN
        # With add_special_tokens=False a single-input template must forward A exactly once.
        if (
            post_processor is not None
            and post_processor["type"] != "ByteLevel"
            and not (
                profile == _Profile.O200K
                and post_processor["type"] == "TemplateProcessing"
                and [piece for piece in post_processor["single"] if "SpecialToken" not in piece]
                == [{"Sequence": {"id": "A", "type_id": 0}}]
            )
        ):
            return None
    else:
        return None
    # Serialization can lose stale special-token membership on a token retagged as ordinary.
    require_special = profile == _Profile.SENTENCEPIECE or (for_fork and tokenizer.split_special_tokens)
    if state["version"] != "1.0" or any(
        not item["content"]
        or (require_special and not item["special"])
        or {k: v for k, v in item.items() if k not in ("id", "content", "special")} != _ADDED_OPTIONS
        for item in state["added_tokens"]
    ):
        return None
    return state, profile


def _unicode_table(o200k: bool = False) -> bytes:
    """Get the property memberships from the same regex engine that runs the live HF split."""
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


def _cut_pairs(vocab: dict[str, int]) -> bytes:
    """The adjacent symbol pairs a vocabulary token holds, one (left, right) u32 pair each, sorted.

    A token's text is the characters it covers, because the only normalizer maps ASCII space to ``▁``. A
    character boundary no token holds is therefore one no token can span, so the two sides of it merge
    independently and the pieces concatenate into the whole text's ids.
    """
    symbols = {token: index for token, index in vocab.items() if len(token) == 1}
    blocked = set()
    for token in vocab:
        for left, right in zip(token, token[1:], strict=False):
            first, second = symbols.get(left), symbols.get(right)
            if first is not None and second is not None:
                blocked.add((first, second))
    pairs = array("I")
    for first, second in sorted(blocked):
        pairs.extend((first, second))
    return pairs.tobytes()


def _vocabulary_tables(model: dict, profile: _Profile) -> tuple[bytes, bytes, bytes, bytes]:
    vocab = model["vocab"]
    if sorted(vocab.values()) != list(range(len(vocab))):
        raise ValueError("Native BPE requires contiguous, unique vocabulary IDs")
    by_id = [b""] * len(vocab)
    if profile == _Profile.SENTENCEPIECE:
        for token, index in vocab.items():
            if len(token) == 1:
                by_id[index] = token.encode()
        for byte in range(256):
            token = f"<0x{byte:02X}>"
            if token not in vocab:
                raise ValueError(f"Native SentencePiece BPE requires all byte-fallback tokens; missing {token}")
            by_id[vocab[token]] = token.encode()
    else:
        # ByteLevel leaves these Latin-1 bytes visible and maps the other bytes above U+00FF.
        unchanged = {*range(33, 127), *range(161, 173), *range(174, 256)}
        shifted = iter(range(256, 512))
        alphabet = {chr(byte if byte in unchanged else next(shifted)): byte for byte in range(256)}
        if not alphabet.keys() <= vocab.keys():
            raise ValueError("Native BPE requires all byte symbols in the vocabulary")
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
    cuts = _cut_pairs(model["vocab"]) if profile == _Profile.SENTENCEPIECE else b""
    return offsets.tobytes(), b"".join(by_id), merges.tobytes(), cuts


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


def _encode_flat(encode: Callable, rows: pa.Array, start: int, count: int, eos_id: int):
    validity, offsets, values = rows.buffers()
    return encode(offsets, values, validity, rows.offset + start, count, pa.types.is_large_string(rows.type), eos_id)


def _build_flat_worker(module, engine) -> FlatWorker:
    return functools.partial(_encode_flat, functools.partial(module.encode_flat, module.build_flat_worker(engine)))


def _load_module(compiler: str, scratch_dir: str) -> ModuleType:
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


def _bind_encoders(module: ModuleType, state: dict, profile: _Profile) -> tuple[_Encode, _FlatFactory | None]:
    classes = b"" if profile == _Profile.SENTENCEPIECE else _unicode_table(profile == _Profile.O200K)
    data = module.build(*_vocabulary_tables(state["model"], profile), classes, *_added_token_tables(state), profile)
    flat = functools.partial(_build_flat_worker, module, data) if profile == _Profile.SENTENCEPIECE else None
    return functools.partial(module.encode, data), flat


def _build_encoders(
    compiler: str, state: dict, scratch_dir: str, profile: _Profile
) -> tuple[_Encode, _FlatFactory | None]:
    return _bind_encoders(_load_module(compiler, scratch_dir), state, profile)


def compile_packed_bpe(scratch_dir: str) -> ModuleType | None:
    """Compile the native code independently of the tokenizer and input; return None if GCC is unavailable."""
    try:
        if compiler := shutil.which("gcc"):
            return _load_module(compiler, scratch_dir)
        logger.warning("Native packed-text BPE unavailable (gcc not found); using the regular bake")
    except (OSError, subprocess.SubprocessError, ImportError) as exc:
        logger.warning("Native packed-text BPE unavailable (%s); using the regular bake", exc)
    return None


def build_compiled_flat_encoder(tokenizer: PreTrainedTokenizerFast, module: ModuleType) -> _FlatFactory | None:
    """Bind the supported live tokenizer to the compiled code, without making a fork-worker copy.

    Gemma's flat encoder is a per-thread worker factory (the SentencePiece profile only), as
    :func:`_build_encoders` returns it; callers create one worker per thread from the factory.
    """
    try:
        if (supported := _supported_state(tokenizer, for_fork=False)) is not None:
            state, profile = supported
            _, flat = _bind_encoders(module, state, profile)
            return flat
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        logger.warning("Flat packed-text BPE unavailable (%s); using the regular bake", exc)
    return None


def _encode_hf(tokenizer: PreTrainedTokenizerFast, texts: list[str]) -> list[list[int]]:
    return tokenizer(texts, add_special_tokens=False, truncation=False, return_attention_mask=False)["input_ids"]


def _verify_flat_probe(factory: _FlatFactory, texts: list[str], expected: list[list[int]]) -> None:
    rows = pa.array(texts, type=pa.string())
    offsets, ids, declined = factory()(rows, 0, len(rows), -1)
    expected_offsets, expected_ids = array("i", [0]), array("i")
    for row in expected:
        expected_ids.extend(row)
        expected_offsets.append(len(expected_ids))
    if declined or offsets != expected_offsets.tobytes() or ids != expected_ids.tobytes():
        raise ValueError("Flat native BPE disagrees with Hugging Face on the startup probe")


def _build_native(tokenizer: PreTrainedTokenizerFast | None, *, scratch_dir: str, num_proc: int) -> _BuiltEncoder:
    """Build and check the native encoder, with a flat worker factory for its SentencePiece profile."""
    native = fallback = flat = None
    if tokenizer is not None:
        try:
            if num_proc > 1 and multiprocess.get_start_method() != "fork":
                logger.debug("Native packed-text BPE requires fork workers; using Hugging Face tokenization")
            elif (supported := _supported_state(tokenizer, for_fork=num_proc > 1)) is not None:
                state, profile = supported
                compiler = shutil.which("gcc")
                if compiler is None:
                    raise FileNotFoundError("gcc not found")
                candidate, flat_candidate = _build_encoders(compiler, state, scratch_dir, profile)
                # A live caller's Rust tokenizer may be locked by another thread when the workers fork.
                probe_tokenizer = copy.deepcopy(tokenizer) if num_proc > 1 else tokenizer
                probe = list(_PROBE)
                if profile == _Profile.O200K:
                    probe.extend(_O200K_PROBE)
                elif profile == _Profile.SENTENCEPIECE:
                    probe.extend(_SENTENCEPIECE_PROBE)
                actual, declined = candidate(probe)
                expected = _encode_hf(probe_tokenizer, probe)
                if declined or actual != expected:
                    raise ValueError("Native BPE disagrees with Hugging Face on the startup probe")
                native, fallback = candidate, probe_tokenizer
                kind = "SentencePiece" if profile == _Profile.SENTENCEPIECE else "byte-level"
                logger.info("Using native %s BPE for packed text", kind)
                if flat_candidate is not None:
                    _verify_flat_probe(flat_candidate, probe, expected)
                    flat = flat_candidate
        except Exception as exc:
            if native is None:
                logger.warning("Native packed-text BPE unavailable (%s); using Hugging Face tokenization", exc)
            else:
                logger.warning("Flat packed-text BPE unavailable (%s); using the existing map", exc)
    return fallback, native, flat


# The loaded extension outlives its scratch directory; the next matching caller consumes this build.
_warmed: tuple[PreTrainedTokenizerFast | None, int, _BuiltEncoder] | None = None


def warm_packed_bpe(tokenizer: PreTrainedTokenizerFast | None, *, scratch_dir: str, num_proc: int) -> None:
    """Build the encoder the next :func:`prepare_packed_bpe` for the same tokenizer and worker count will use, so a
    caller can overlap the build with other work."""
    global _warmed
    _warmed = (tokenizer, num_proc, _build_native(tokenizer, scratch_dir=scratch_dir, num_proc=num_proc))


def take_flat_encoder(tokenizer: PreTrainedTokenizerFast, *, scratch_dir: str, num_proc: int) -> _FlatFactory | None:
    """Take the checked flat factory, leaving an unsupported or failed build for the map to consume."""
    global _warmed
    if _warmed is None or _warmed[0] is not tokenizer or _warmed[1] != num_proc:
        _warmed = (tokenizer, num_proc, _build_native(tokenizer, scratch_dir=scratch_dir, num_proc=num_proc))
    flat = _warmed[2][2]
    if flat is not None:
        _warmed = None
    return flat


@contextlib.contextmanager
def prepare_packed_bpe(
    tokenizer: PreTrainedTokenizerFast | None, *, scratch_dir: str, num_proc: int
) -> Iterator[_Encode | None]:
    """Compile and check one optional encoder before this map forks its workers; a warmed one for the same tokenizer
    is reused as is."""
    global _warmed
    if _warmed is not None and _warmed[0] is tokenizer and _warmed[1] == num_proc:
        fallback, native, _ = _warmed[2]
    else:
        fallback, native, _ = _build_native(tokenizer, scratch_dir=scratch_dir, num_proc=num_proc)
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
