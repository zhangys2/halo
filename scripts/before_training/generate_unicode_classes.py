"""Regenerate the committed byte-level BPE Unicode class table.

The table is fixed: it depends only on the five property regexes in ``native_packed_bpe`` and the
regex engine's Unicode data, so it is built once here and committed as ``unicode_classes.py``.
Running this script with the pinned interpreter must reproduce that file byte for byte.
"""

import argparse
import base64
import hashlib
import textwrap
import unicodedata
import zlib
from pathlib import Path

import tokenizers

from halo.data.preprocessed import native_packed_bpe

_TEMPLATE = '''"""Precomputed Unicode property classes for the byte-level BPE class table.

The native encoder's class table enumerates all 1,114,112 code points through five property regexes,
which costs about 0.6 s on a slow host once per run. The result depends only on those regexes and the
regex engine's Unicode data, not on the tokenizer, so it is committed here and returned whenever the
running interpreter and tokenizers match the recorded versions. Otherwise ``table`` returns ``None``
and the encoder rebuilds the table from the regexes.
"""

import base64
import unicodedata
import zlib

import tokenizers

# The interpreter and tokenizers versions the committed table was generated against.
_VERSIONS = ("{unidata}", "{tokenizers}")
# SHA-256 of the uncompressed table, so regeneration can prove it matches.
_SHA256 = "{sha}"
# zlib-compressed, base85-encoded table.
_CLASSES = (
{lines}
)


def table() -> bytes | None:
    """Return the committed class table when the running versions match, else ``None``."""
    if (unicodedata.unidata_version, tokenizers.__version__) != _VERSIONS:
        return None
    return zlib.decompress(base64.b85decode(_CLASSES))
'''


def render(table: bytes) -> str:
    """Render the ``unicode_classes`` module for one class table."""
    blob = base64.b85encode(zlib.compress(table, 9)).decode()
    lines = "\n".join(f'    "{chunk}"' for chunk in textwrap.wrap(blob, 96))
    return _TEMPLATE.format(
        unidata=unicodedata.unidata_version,
        tokenizers=tokenizers.__version__,
        sha=hashlib.sha256(table).hexdigest(),
        lines=lines,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="module to rewrite; printed to stdout when omitted")
    args = parser.parse_args()
    source = render(native_packed_bpe._build_unicode_table())
    if args.write is None:
        print(source, end="")
    else:
        args.write.write_text(source)


if __name__ == "__main__":
    main()
