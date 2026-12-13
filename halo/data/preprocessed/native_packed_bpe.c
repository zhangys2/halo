#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    UPPER = 1, LOWER = 2, LETTER = 4, NUMBER = 8, SPACE = 16,
    NEWLINE = 32, ASCII_SPACE = 64, SLASH = 128,
    MAX_PIECE_BYTES = 128
};

typedef struct {
    PyObject *buffers;
    const unsigned char *offsets, *vocab, *merges, *classes, *added_offsets, *added_tokens;
    uint32_t *words, *pairs;
    uint32_t bytes[256], added_starts[257];
    size_t word_mask, pair_mask;
    int o200k;
} Bpe;

typedef struct {
    const unsigned char *end;
    unsigned char flags;
} Character;

typedef struct {
    uint32_t id, rank;
} Symbol;

static uint32_t read_u32(const unsigned char *buffer, size_t index) {
    uint32_t value;
    memcpy(&value, buffer + index * sizeof(value), sizeof(value));
    return value;
}

static uint32_t word_hash(const unsigned char *word, size_t length) {
    uint32_t hash = UINT32_C(2166136261);
    for (size_t i = 0; i < length; i++)
        hash = (hash ^ word[i]) * UINT32_C(16777619);
    return hash ^ (hash >> 16);
}

static uint32_t word_at(const Bpe *bpe, const unsigned char *word, size_t length) {
    size_t slot = word_hash(word, length) & bpe->word_mask;
    while (bpe->words[slot]) {
        uint32_t id = bpe->words[slot] - 1;
        uint32_t start = read_u32(bpe->offsets, id);
        if (read_u32(bpe->offsets, id + 1) - start == length &&
            !memcmp(word, bpe->vocab + start, length))
            return id;
        slot = (slot + 1) & bpe->word_mask;
    }
    return UINT32_MAX;
}

static size_t pair_slot(const Bpe *bpe, uint32_t left, uint32_t right) {
    uint64_t key = ((uint64_t)left << 32) | right;
    key = (key ^ (key >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    key = (key ^ (key >> 27)) * UINT64_C(0x94d049bb133111eb);
    size_t slot = (key ^ (key >> 31)) & bpe->pair_mask;
    while (bpe->pairs[slot]) {
        size_t index = (size_t)(bpe->pairs[slot] - 1) * 3;
        if (read_u32(bpe->merges, index) == left && read_u32(bpe->merges, index + 1) == right)
            break;
        slot = (slot + 1) & bpe->pair_mask;
    }
    return slot;
}

static size_t table_capacity(size_t count) {
    size_t capacity = 1;
    while (capacity / 2 < count)
        capacity *= 2;
    return capacity;
}

static void free_bpe(Bpe *bpe) {
    Py_XDECREF(bpe->buffers);
    PyMem_Free(bpe->words);
    PyMem_Free(bpe->pairs);
    PyMem_Free(bpe);
}

static void release_bpe(PyObject *capsule) {
    free_bpe(PyCapsule_GetPointer(capsule, "_halo_packed_bpe"));
}

static int index_added_tokens(Bpe *bpe, uint32_t count, size_t size) {
    uint32_t start = 0, first_byte = 0;
    if (read_u32(bpe->added_offsets, 0) != 0 || read_u32(bpe->added_offsets, count) != size)
        return -1;
    for (uint32_t index = 0, previous = 0; index < count; index++) {
        uint32_t end = read_u32(bpe->added_offsets, index + 1);
        if (end <= start || end > size)
            return -1;
        if (index) {
            size_t left = start - previous, right = end - start;
            if (memcmp(bpe->added_tokens + previous, bpe->added_tokens + start, left < right ? left : right) >= 0)
                return -1;
        }
        while (first_byte <= bpe->added_tokens[start])
            bpe->added_starts[first_byte++] = index;
        previous = start;
        start = end;
    }
    while (first_byte <= 256)
        bpe->added_starts[first_byte++] = count;
    return 0;
}

static PyObject *build(PyObject *Py_UNUSED(self), PyObject *args) {
    const unsigned char *offsets, *vocab, *merges, *classes, *added_offsets, *added_tokens;
    Py_ssize_t offset_size, vocab_size, merge_size, class_size, added_offset_size, added_size;
    int o200k;
    if (!PyArg_ParseTuple(args, "y#y#y#y#y#y#p", &offsets, &offset_size, &vocab, &vocab_size,
                         &merges, &merge_size, &classes, &class_size, &added_offsets, &added_offset_size,
                         &added_tokens, &added_size, &o200k))
        return NULL;
    if (offset_size < 4 || offset_size % 4 || merge_size % 12 || class_size != 0x110000 ||
        added_offset_size < 4 || added_offset_size % 4 || added_offset_size / 4 >= UINT32_MAX ||
        offset_size / 4 >= UINT32_MAX || merge_size / 12 >= UINT32_MAX) {
        PyErr_SetString(PyExc_ValueError, "Invalid byte-level BPE tables");
        return NULL;
    }
    size_t vocab_count = (size_t)offset_size / 4 - 1, merge_count = (size_t)merge_size / 12;
    Bpe *bpe = PyMem_Calloc(1, sizeof(*bpe));
    if (!bpe)
        return PyErr_NoMemory();
    bpe->buffers = Py_NewRef(args);
    bpe->offsets = offsets;
    bpe->vocab = vocab;
    bpe->merges = merges;
    bpe->classes = classes;
    bpe->added_offsets = added_offsets;
    bpe->added_tokens = added_tokens;
    bpe->o200k = o200k;
    if (index_added_tokens(bpe, (uint32_t)(added_offset_size / 4 - 1), (size_t)added_size) < 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid byte-level BPE added-token table");
        goto fail;
    }
    size_t word_capacity = table_capacity(vocab_count), pair_capacity = table_capacity(merge_count);
    bpe->word_mask = word_capacity - 1;
    bpe->pair_mask = pair_capacity - 1;
    bpe->words = PyMem_Calloc(word_capacity, sizeof(*bpe->words));
    bpe->pairs = PyMem_Calloc(pair_capacity, sizeof(*bpe->pairs));
    if (!bpe->words || !bpe->pairs) {
        PyErr_NoMemory();
        goto fail;
    }
    for (uint32_t id = 0; id < vocab_count; id++) {
        uint32_t start = read_u32(offsets, id), end = read_u32(offsets, id + 1);
        if (end < start || end > (size_t)vocab_size)
            goto invalid;
        if (start == end)
            continue;
        size_t slot = word_hash(vocab + start, end - start) & bpe->word_mask;
        while (bpe->words[slot])
            slot = (slot + 1) & bpe->word_mask;
        bpe->words[slot] = id + 1;
    }
    for (unsigned int byte = 0; byte < 256; byte++) {
        unsigned char key = (unsigned char)byte;
        bpe->bytes[byte] = word_at(bpe, &key, 1);
        if (bpe->bytes[byte] == UINT32_MAX)
            goto invalid;
    }
    for (uint32_t rank = 0; rank < merge_count; rank++) {
        size_t index = (size_t)rank * 3;
        uint32_t left = read_u32(merges, index), right = read_u32(merges, index + 1);
        if (left >= vocab_count || right >= vocab_count || read_u32(merges, index + 2) >= vocab_count)
            goto invalid;
        bpe->pairs[pair_slot(bpe, left, right)] = rank + 1;
    }
    PyObject *capsule = PyCapsule_New(bpe, "_halo_packed_bpe", release_bpe);
    if (capsule)
        return capsule;
    goto fail;

invalid:
    PyErr_SetString(PyExc_ValueError, "Invalid byte-level BPE vocabulary or merges");
fail:
    free_bpe(bpe);
    return NULL;
}

static int append_id(PyObject *output, uint32_t id) {
    PyObject *number = PyLong_FromUnsignedLong(id);
    if (!number)
        return -1;
    int result = PyList_Append(output, number);
    Py_DECREF(number);
    return result;
}

static int encode_piece(const Bpe *bpe, const unsigned char *text, size_t length, PyObject *output) {
    uint32_t id = word_at(bpe, text, length);
    if (id != UINT32_MAX)
        return append_id(output, id);
    if (length > MAX_PIECE_BYTES)
        return 1;
    Symbol symbols[MAX_PIECE_BYTES];
    for (size_t i = 0; i < length; i++)
        symbols[i].id = bpe->bytes[text[i]];
    for (size_t i = 0; i + 1 < length; i++)
        symbols[i].rank = bpe->pairs[pair_slot(bpe, symbols[i].id, symbols[i + 1].id)];
    while (length > 1) {
        uint32_t best = UINT32_MAX;
        size_t at = 0;
        for (size_t i = 0; i + 1 < length; i++) {
            uint32_t rank = symbols[i].rank;
            if (rank && rank < best) {
                best = rank;
                at = i;
            }
        }
        if (best == UINT32_MAX)
            break;
        symbols[at].id = read_u32(bpe->merges, (size_t)(best - 1) * 3 + 2);
        length--;
        memmove(symbols + at + 1, symbols + at + 2, (length - at - 1) * sizeof(*symbols));
        if (at > 0)
            symbols[at - 1].rank = bpe->pairs[pair_slot(bpe, symbols[at - 1].id, symbols[at].id)];
        if (at + 1 < length)
            symbols[at].rank = bpe->pairs[pair_slot(bpe, symbols[at].id, symbols[at + 1].id)];
    }
    for (size_t i = 0; i < length; i++)
        if (append_id(output, symbols[i].id) < 0)
            return -1;
    return 0;
}

static inline __attribute__((always_inline)) int read_character(const Bpe *bpe, const unsigned char *text,
                                                                 const unsigned char *limit, Character *out) {
    // A Python str always decodes here, so no rejecting branch runs in practice. The bounds keep a malformed
    // sequence from reading past ``limit`` or from indexing the class table outside its 0x110000 entries.
    const unsigned char *cursor = text;
    uint32_t point = *cursor++;
    if (point < 0x80) {
        out->end = cursor;
        out->flags = bpe->classes[point];
        return 0;
    }
    if (point <= 0xDF) {
        if (point < 0xC2 || cursor >= limit)
            return 1;
        unsigned char second = *cursor++;
        if ((second & 0xC0) != 0x80)
            return 1;
        point = ((point & 0x1F) << 6) | (second & 0x3F);
        if (point < 0x80)
            return 1;
        out->end = cursor;
        out->flags = bpe->classes[point];
        return 0;
    }
    if (point <= 0xEF) {
        if ((size_t)(limit - cursor) < 2)
            return 1;
        unsigned char second = cursor[0], third = cursor[1];
        if ((second & 0xC0) != 0x80 || (third & 0xC0) != 0x80)
            return 1;
        point = ((point & 0x0F) << 12) | ((second & 0x3F) << 6) | (third & 0x3F);
        if (point < 0x800 || (point >= 0xD800 && point < 0xE000))
            return 1;
        out->end = cursor + 2;
        out->flags = bpe->classes[point];
        return 0;
    }
    uint32_t extra = 3, minimum = 0x10000;
    if (point > 0xF4)
        return 1;
    point &= 0x07;
    if ((size_t)(limit - cursor) < extra)
        return 1;
    while (extra--) {
        unsigned char byte = *cursor++;
        if ((byte & 0xC0) != 0x80)
            return 1;
        point = (point << 6) | (byte & 0x3F);
    }
    if (point < minimum || point >= 0x110000 || (point >= 0xD800 && point < 0xE000))
        return 1;
    out->end = cursor;
    out->flags = bpe->classes[point];
    return 0;
}

static const unsigned char *word_end(const Bpe *bpe, const unsigned char *start, const unsigned char *limit,
                                     int need_lower) {
    const unsigned char *end = start, *last_overlap = start;
    Character c;
    while (end < limit) {
        if (read_character(bpe, end, limit, &c))
            return NULL;
        if (!(c.flags & UPPER))
            break;
        end = c.end;
        if (c.flags & LOWER)
            last_overlap = end;
    }
    if (!need_lower && end == start)
        return start;
    const unsigned char *upper_end = end;
    while (end < limit) {
        if (read_character(bpe, end, limit, &c))
            return NULL;
        if (!(c.flags & LOWER))
            break;
        end = c.end;
    }
    return need_lower && end == upper_end ? last_overlap : end;
}

static const unsigned char *contraction_end(const unsigned char *end, const unsigned char *limit) {
    if (limit - end < 2 || *end != '\'')
        return end;
    const unsigned char *suffix = end + 1;
    switch (*suffix | 0x20) {
        case 's': case 't': case 'm': case 'd':
            return suffix + 1;
        case 'r': case 'v':
            if (limit - suffix >= 2 && (suffix[1] | 0x20) == 'e')
                return suffix + 2;
            break;
        case 'l':
            if (limit - suffix >= 2 && (suffix[1] | 0x20) == 'l')
                return suffix + 2;
            break;
    }
    // Long s (U+017F) is the non-ASCII equivalent of a contraction letter.
    if (limit - suffix >= 2 && suffix[0] == 0xC5 && suffix[1] == 0xBF)
        return suffix + 2;
    return end;
}

static const unsigned char *split_end(const Bpe *bpe, const unsigned char *start, const unsigned char *limit) {
    Character first, c;
    if (read_character(bpe, start, limit, &first))
        return NULL;
    int prefixed = !(first.flags & (LETTER | NUMBER | NEWLINE)) && first.end < limit;
    // The two word alternatives each try the optional prefix before backing out of it.
    for (int need_lower = 1; need_lower >= 0; need_lower--) {
        if (prefixed) {
            const unsigned char *end = word_end(bpe, first.end, limit, need_lower);
            if (!end)
                return NULL;
            if (end > first.end)
                return bpe->o200k ? contraction_end(end, limit) : end;
        }
        const unsigned char *end = word_end(bpe, start, limit, need_lower);
        if (!end)
            return NULL;
        if (end > start)
            return bpe->o200k ? contraction_end(end, limit) : end;
    }
    if (first.flags & NUMBER) {
        const unsigned char *end = first.end;
        for (int count = 1; bpe->o200k && count < 3 && end < limit; count++) {
            if (read_character(bpe, end, limit, &c))
                return NULL;
            if (!(c.flags & NUMBER))
                break;
            end = c.end;
        }
        return end;
    }
    const unsigned char *punctuation = first.flags & ASCII_SPACE ? first.end : start;
    const unsigned char *end = punctuation;
    while (end < limit) {
        if (read_character(bpe, end, limit, &c))
            return NULL;
        if (c.flags & (SPACE | LETTER | NUMBER))
            break;
        end = c.end;
    }
    if (end > punctuation) {
        while (end < limit) {
            if (read_character(bpe, end, limit, &c))
                return NULL;
            if (!(c.flags & (NEWLINE | SLASH)))
                break;
            end = c.end;
        }
        return end;
    }
    const unsigned char *newline_end = start, *last = start;
    end = start;
    while (end < limit) {
        if (read_character(bpe, end, limit, &c))
            return NULL;
        if (!(c.flags & SPACE))
            break;
        last = end;
        end = c.end;
        if (c.flags & NEWLINE)
            newline_end = end;
    }
    if (newline_end > start)
        return newline_end;
    // The negative lookahead leaves the final whitespace character before a nonspace.
    return end < limit && last > start ? last : end;
}

static int contains_added_token(const Bpe *bpe, const unsigned char *text, const unsigned char *limit) {
    if (!bpe->added_starts[256])
        return 0;
    for (; text < limit; text++) {
        uint32_t low = bpe->added_starts[*text], high = bpe->added_starts[*text + 1];
        // The table is prefix-free, so a matching prefix compares equal at any document position.
        while (low < high) {
            uint32_t index = low + (high - low) / 2;
            uint32_t start = read_u32(bpe->added_offsets, index);
            size_t length = read_u32(bpe->added_offsets, index + 1) - start;
            size_t remaining = (size_t)(limit - text);
            int order = memcmp(text, bpe->added_tokens + start, length < remaining ? length : remaining);
            if (!order && length <= remaining)
                return 1;
            if (order <= 0)
                high = index;
            else
                low = index + 1;
        }
    }
    return 0;
}

static PyObject *encode_document(const Bpe *bpe, PyObject *text_obj) {
    Py_ssize_t size;
    const unsigned char *text = (const unsigned char *)PyUnicode_AsUTF8AndSize(text_obj, &size);
    if (!text) {
        // A lone surrogate is not UTF-8. Hugging Face rejects it the same way the oracle does, so decline just this
        // document and keep the encoder for later batches.
        PyErr_Clear();
        Py_RETURN_NONE;
    }
    const unsigned char *limit = text + size;
    if (contains_added_token(bpe, text, limit))
        Py_RETURN_NONE;
    PyObject *output = PyList_New(0);
    if (output) {
        for (const unsigned char *start = text; start < limit;) {
            const unsigned char *end = split_end(bpe, start, limit);
            if (!end) {
                Py_DECREF(output);
                Py_RETURN_NONE;
            }
            int status = encode_piece(bpe, start, (size_t)(end - start), output);
            if (status < 0) {
                Py_DECREF(output);
                return NULL;
            }
            if (status > 0) {
                Py_DECREF(output);
                Py_RETURN_NONE;
            }
            start = end;
        }
    }
    return output;
}

/* A flat sink: the ids of every document in one int32 buffer, grown with libc so the encoding loop can run without
   the GIL. Only the caller's own sink is written, so several threads may encode at once against one Bpe.
   The piece walk is the same one encode_piece uses, so Tekken and o200k share it; split_end carries the dialect. */
typedef struct {
    int32_t *ids;
    size_t count, capacity;
    int failed;
} IdSink;

static int sink_push(IdSink *sink, uint32_t id) {
    if (sink->failed)
        return -1;
    if (sink->count == INT32_MAX)
        return -1;
    if (sink->count == sink->capacity) {
        size_t capacity = sink->capacity ? sink->capacity * 2 : 4096;
        int32_t *grown = realloc(sink->ids, capacity * sizeof(*grown));
        if (!grown) {
            sink->failed = 1;
            return -1;
        }
        sink->ids = grown;
        sink->capacity = capacity;
    }
    sink->ids[sink->count++] = (int32_t)id;
    return 0;
}

static int encode_piece_sink(const Bpe *bpe, const unsigned char *text, size_t length, IdSink *sink) {
    uint32_t id = word_at(bpe, text, length);
    if (id != UINT32_MAX)
        return sink_push(sink, id);
    if (length > MAX_PIECE_BYTES)
        return 1;
    Symbol symbols[MAX_PIECE_BYTES];
    for (size_t i = 0; i < length; i++)
        symbols[i].id = bpe->bytes[text[i]];
    for (size_t i = 0; i + 1 < length; i++)
        symbols[i].rank = bpe->pairs[pair_slot(bpe, symbols[i].id, symbols[i + 1].id)];
    size_t count = length;
    while (count > 1) {
        uint32_t best = UINT32_MAX;
        size_t at = 0;
        for (size_t i = 0; i + 1 < count; i++) {
            uint32_t rank = symbols[i].rank;
            if (rank && rank < best) {
                best = rank;
                at = i;
            }
        }
        if (best == UINT32_MAX)
            break;
        symbols[at].id = read_u32(bpe->merges, (size_t)(best - 1) * 3 + 2);
        count--;
        memmove(symbols + at + 1, symbols + at + 2, (count - at - 1) * sizeof(*symbols));
        if (at > 0)
            symbols[at - 1].rank = bpe->pairs[pair_slot(bpe, symbols[at - 1].id, symbols[at].id)];
        if (at + 1 < count)
            symbols[at].rank = bpe->pairs[pair_slot(bpe, symbols[at].id, symbols[at + 1].id)];
    }
    for (size_t i = 0; i < count; i++)
        if (sink_push(sink, symbols[i].id) < 0)
            return -1;
    return 0;
}

/* One row of the caller's buffer run: -1 declined, 0 nothing to encode (null or empty), 1 encoded. */
static int encode_row_sink(const Bpe *bpe, const unsigned char *text, size_t length, IdSink *sink, int32_t eos_id) {
    if (!text || !length)
        return 0;
    const unsigned char *limit = text + length;
    if (contains_added_token(bpe, text, limit))
        return -1;
    for (const unsigned char *start = text; start < limit;) {
        const unsigned char *end = split_end(bpe, start, limit);
        if (!end)
            return -1;
        int status = encode_piece_sink(bpe, start, (size_t)(end - start), sink);
        if (status < 0)
            return -2;
        if (status > 0)
            return -1;
        start = end;
    }
    if (eos_id >= 0 && sink_push(sink, (uint32_t)eos_id) < 0)
        return -2;
    return 1;
}

/* encode_flat(capsule, offsets_address, offsets_size, data_address, data_size, validity_address, validity_size,
   row_start, row_count, wide_offsets, eos_id) -> (offsets bytes, ids bytes, declined indices): encodes a run of rows
   of one Arrow string array straight from its buffers, with the GIL released, and returns raw int32 buffers plus the
   rows it declined so the caller can take them to Hugging Face. */
static PyObject *encode_flat(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *capsule;
    unsigned long long offsets_address, data_address, validity_address;
    Py_ssize_t offsets_size, data_size, validity_size, row_start, row_count;
    int wide, eos_id;
    if (!PyArg_ParseTuple(args, "OKnKnKnnnpi", &capsule, &offsets_address, &offsets_size, &data_address, &data_size,
                          &validity_address, &validity_size, &row_start, &row_count, &wide, &eos_id))
        return NULL;
    const Bpe *bpe = PyCapsule_GetPointer(capsule, "_halo_packed_bpe");
    if (!bpe)
        return NULL;
    if (row_start < 0 || row_count < 0 || offsets_size < (row_start + row_count + 1) * (wide ? 8 : 4) ||
        data_size < 0)
        return PyErr_Format(PyExc_ValueError, "Invalid row range for the text column buffers");
    const unsigned char *offsets = (const unsigned char *)(uintptr_t)offsets_address;
    const unsigned char *data = (const unsigned char *)(uintptr_t)data_address;
    const unsigned char *validity = (const unsigned char *)(uintptr_t)validity_address;
    if (!offsets || (!data && data_size) ||
        (validity && validity_size < (row_start + row_count + 7) / 8))
        return PyErr_Format(PyExc_ValueError, "Invalid text column buffers");
    const size_t rows = (size_t)row_count;
    int32_t *counts = calloc(rows + 1, sizeof(*counts));
    if (!counts)
        return PyErr_NoMemory();
    IdSink sink = {0};
    size_t declined_count = 0;
    size_t *declined = rows ? malloc(rows * sizeof(*declined)) : NULL;
    if (rows && !declined) {
        free(counts);
        return PyErr_NoMemory();
    }

    int failed = 0;
    Py_BEGIN_ALLOW_THREADS
    for (size_t row = 0; row < rows; row++) {
        size_t index = (size_t)row_start + row;
        int64_t start = wide ? (int64_t)((const int64_t *)offsets)[index] : (int64_t)((const int32_t *)offsets)[index];
        int64_t end =
            wide ? (int64_t)((const int64_t *)offsets)[index + 1] : (int64_t)((const int32_t *)offsets)[index + 1];
        if (start < 0 || end < start || (size_t)end > (size_t)data_size) {
            failed = 1;
            break;
        }
        int present = !validity || (validity[index >> 3] >> (index & 7)) & 1;
        int status = present && end > start
            ? encode_row_sink(bpe, data + start, (size_t)(end - start), &sink, eos_id) : 0;
        if (status == -2) {
            failed = 1;
            break;
        }
        if (status < 0) {
            declined[declined_count++] = row;
            sink.count = (size_t)counts[row];
        }
        counts[row + 1] = (int32_t)sink.count;
    }
    Py_END_ALLOW_THREADS

    if (failed) {
        free(counts);
        free(declined);
        free(sink.ids);
        return PyErr_NoMemory();
    }
    PyObject *declined_list = PyList_New((Py_ssize_t)declined_count);
    if (!declined_list) {
        free(counts);
        free(declined);
        free(sink.ids);
        return NULL;
    }
    for (size_t index = 0; index < declined_count; index++) {
        PyObject *number = PyLong_FromSize_t(declined[index]);
        if (!number) {
            Py_DECREF(declined_list);
            free(counts);
            free(declined);
            free(sink.ids);
            return NULL;
        }
        PyList_SET_ITEM(declined_list, (Py_ssize_t)index, number);
    }
    free(declined);
    PyObject *offsets_bytes = PyBytes_FromStringAndSize((const char *)counts, (Py_ssize_t)(rows + 1) * 4);
    PyObject *ids_bytes = PyBytes_FromStringAndSize((const char *)sink.ids, (Py_ssize_t)sink.count * 4);
    free(counts);
    free(sink.ids);
    if (!offsets_bytes || !ids_bytes) {
        Py_XDECREF(offsets_bytes);
        Py_XDECREF(ids_bytes);
        Py_DECREF(declined_list);
        return NULL;
    }
    PyObject *result = Py_BuildValue("NNN", offsets_bytes, ids_bytes, declined_list);
    if (!result) {
        Py_DECREF(offsets_bytes);
        Py_DECREF(ids_bytes);
        Py_DECREF(declined_list);
    }
    return result;
}

typedef struct {
    const unsigned char *ids;
    int32_t length, order, bin;
} PackDocument;

typedef struct {
    int32_t tokens, documents;
} PackBin;

typedef struct {
    int32_t free, bin;
} PackSpace;

static int compare_documents(const void *left, const void *right) {
    const PackDocument *a = left, *b = right;
    return a->length == b->length ? a->order - b->order : b->length - a->length;
}

static int32_t find_space(const PackSpace *active, int32_t size, int32_t free, int after_equal) {
    int32_t first = 0;
    while (first < size) {
        int32_t middle = first + (size - first) / 2;
        if (active[middle].free < free || (after_equal && active[middle].free == free))
            first = middle + 1;
        else
            size = middle;
    }
    return first;
}

static int32_t assign_bins(PackDocument *documents, PackBin *bins, PackSpace *active,
                           int32_t count, int32_t capacity) {
    qsort(documents, count, sizeof(*documents), compare_documents);
    int32_t bin_count = 0, active_count = 0;
    for (int32_t i = 0; i < count; i++) {
        PackDocument *doc = &documents[i];
        int32_t at = find_space(active, active_count, doc->length, 0);
        int32_t bin, free;
        if (at == active_count) {
            bin = bin_count++;
            free = capacity;
        } else {
            bin = active[at].bin;
            free = active[at].free;
            active_count--;
            memmove(active + at, active + at + 1, (active_count - at) * sizeof(*active));
        }
        doc->bin = bin;
        bins[bin].tokens += doc->length;
        bins[bin].documents++;
        free -= doc->length;
        if (free) {
            at = find_space(active, active_count, free, 1);
            memmove(active + at + 1, active + at, (active_count - at) * sizeof(*active));
            active[at] = (PackSpace){free, bin};
            active_count++;
        }
    }
    return bin_count;
}

typedef struct {
    Py_buffer offsets, ids;
    Py_ssize_t first, end;
} PackSpan;

/* Input spans may cross encode calls; output offsets and children are Arrow int32 buffers. */
static PyObject *pack_bfd(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *spans;
    int capacity, count;
    if (!PyArg_ParseTuple(args, "O!ii", &PyList_Type, &spans, &capacity, &count))
        return NULL;
    if (count < 1 || capacity < 1)
        return PyErr_Format(PyExc_ValueError, "BFD needs nonempty documents and a positive capacity");

    Py_ssize_t span_count = PyList_GET_SIZE(spans);
    PackSpan *input = PyMem_Calloc(span_count, sizeof(*input));
    PackDocument *documents = PyMem_Malloc((size_t)count * sizeof(*documents));
    PackBin *bins = PyMem_Calloc(count, sizeof(*bins));
    PackSpace *active = PyMem_Malloc((size_t)count * sizeof(*active));
    PyObject *offsets = NULL, *ids = NULL, *length_offsets = NULL, *lengths = NULL, *result = NULL;
    if (!input || !documents || !bins || !active) {
        PyErr_NoMemory();
        goto done;
    }
    for (Py_ssize_t i = 0; i < span_count; i++) {
        PackSpan *span = &input[i];
        if (!PyArg_ParseTuple(PyList_GET_ITEM(spans, i), "y*y*nn", &span->offsets, &span->ids,
                              &span->first, &span->end))
            goto done;
        if (span->first < 0 || span->end < span->first ||
            span->end >= span->offsets.len / (Py_ssize_t)sizeof(int32_t)) {
            PyErr_SetString(PyExc_ValueError, "Invalid document span for BFD");
            goto done;
        }
    }

    int failed = 0;
    int32_t seen = 0, bin_count = 0;
    int64_t tokens = 0;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < span_count && !failed; i++) {
        const PackSpan *span = &input[i];
        const unsigned char *bounds = span->offsets.buf, *values = span->ids.buf;
        uint32_t start = read_u32(bounds, span->first);
        for (Py_ssize_t j = span->first; j < span->end; j++) {
            uint32_t end = read_u32(bounds, j + 1);
            if (end < start || end > (size_t)span->ids.len / sizeof(int32_t)) {
                failed = 1;
                break;
            }
            if (end > start) {
                if (seen == count) {
                    failed = 1;
                    break;
                }
                uint32_t size = end - start;
                int32_t length = size > (uint32_t)capacity ? capacity : (int32_t)size;
                documents[seen] = (PackDocument){values + (size_t)start * sizeof(int32_t), length, seen, 0};
                tokens += length;
                seen++;
            }
            start = end;
        }
    }
    if (!failed && seen == count && tokens <= INT32_MAX)
        bin_count = assign_bins(documents, bins, active, count, capacity);
    Py_END_ALLOW_THREADS
    if (!bin_count) {
        PyErr_SetString(PyExc_ValueError, "BFD received inconsistent document counts or offsets");
        goto done;
    }

    Py_ssize_t offset_bytes = ((Py_ssize_t)bin_count + 1) * sizeof(int32_t);
    offsets = PyBytes_FromStringAndSize(NULL, offset_bytes);
    length_offsets = PyBytes_FromStringAndSize(NULL, offset_bytes);
    ids = PyBytes_FromStringAndSize(NULL, tokens * sizeof(int32_t));
    lengths = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)count * sizeof(int32_t));
    if (!offsets || !length_offsets || !ids || !lengths)
        goto done;

    int32_t *token_offsets = (int32_t *)PyBytes_AS_STRING(offsets);
    int32_t *seq_offsets = (int32_t *)PyBytes_AS_STRING(length_offsets);
    int32_t *token_values = (int32_t *)PyBytes_AS_STRING(ids);
    int32_t *seq_values = (int32_t *)PyBytes_AS_STRING(lengths);
    Py_BEGIN_ALLOW_THREADS
    token_offsets[0] = seq_offsets[0] = 0;
    for (int32_t i = 0; i < bin_count; i++) {
        token_offsets[i + 1] = token_offsets[i] + bins[i].tokens;
        seq_offsets[i + 1] = seq_offsets[i] + bins[i].documents;
        bins[i] = (PackBin){token_offsets[i], seq_offsets[i]};
    }
    for (int32_t i = 0; i < count; i++) {
        const PackDocument *doc = &documents[i];
        PackBin *bin = &bins[doc->bin];
        memcpy(token_values + bin->tokens, doc->ids, (size_t)doc->length * sizeof(int32_t));
        bin->tokens += doc->length;
        seq_values[bin->documents++] = doc->length;
    }
    Py_END_ALLOW_THREADS
    result = PyTuple_Pack(4, offsets, ids, length_offsets, lengths);

done:
    if (input) {
        for (Py_ssize_t i = 0; i < span_count; i++) {
            if (input[i].offsets.obj)
                PyBuffer_Release(&input[i].offsets);
            if (input[i].ids.obj)
                PyBuffer_Release(&input[i].ids);
        }
    }
    PyMem_Free(input);
    PyMem_Free(documents);
    PyMem_Free(bins);
    PyMem_Free(active);
    Py_XDECREF(offsets);
    Py_XDECREF(ids);
    Py_XDECREF(length_offsets);
    Py_XDECREF(lengths);
    return result;
}

static PyObject *encode(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *capsule, *texts;
    if (!PyArg_ParseTuple(args, "OO!", &capsule, &PyList_Type, &texts))
        return NULL;
    const Bpe *bpe = PyCapsule_GetPointer(capsule, "_halo_packed_bpe");
    if (!bpe)
        return NULL;
    Py_ssize_t size = PyList_GET_SIZE(texts);
    PyObject *output = PyList_New(size);
    if (!output)
        return NULL;
    PyObject *declined = PyList_New(0);
    if (!declined) {
        Py_DECREF(output);
        return NULL;
    }
    for (Py_ssize_t i = 0; i < size; i++) {
        PyObject *text = PyList_GetItem(texts, i);
        if (!text)
            goto fail;
        Py_INCREF(text);
        PyObject *ids = encode_document(bpe, text);
        Py_DECREF(text);
        if (ids == Py_None) {
            Py_DECREF(ids);
            PyObject *index = PyLong_FromSsize_t(i);
            if (!index)
                goto fail;
            int status = PyList_Append(declined, index);
            Py_DECREF(index);
            if (status < 0)
                goto fail;
            ids = PyList_New(0);
        }
        if (!ids)
            goto fail;
        PyList_SET_ITEM(output, i, ids);
    }
    return Py_BuildValue("NN", output, declined);

fail:
    Py_DECREF(output);
    Py_DECREF(declined);
    return NULL;
}

static PyMethodDef methods[] = {
    {"build", build, METH_VARARGS, NULL},
    {"encode", encode, METH_VARARGS, NULL},
    {"encode_flat", encode_flat, METH_VARARGS, NULL},
    {"pack_bfd", pack_bfd, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_halo_packed_bpe",
    .m_size = -1,
    .m_methods = methods,
};

PyMODINIT_FUNC PyInit__halo_packed_bpe(void) {
    return PyModule_Create(&module);
}
