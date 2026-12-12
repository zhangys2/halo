#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>

enum {
    UPPER = 1, LOWER = 2, LETTER = 4, NUMBER = 8, SPACE = 16,
    NEWLINE = 32, ASCII_SPACE = 64, SLASH = 128,
    MAX_PIECE_BYTES = 128,
    /* The SentencePiece piece memo's bounds, per process: each fork remembers its own pieces. */
    MEMO_SLOTS = 1 << 20, MEMO_ENTRIES = 1 << 19, MEMO_KEY_BYTES = 1 << 22, MEMO_ID_SLOTS = 1 << 21
};

enum { TEKKEN, O200K, SENTENCEPIECE };

typedef struct {
    uint32_t key_start, key_length, id_start, id_count;
} MemoEntry;

typedef struct {
    PyObject *buffers;
    const unsigned char *offsets, *vocab, *merges, *classes, *added_offsets, *added_tokens;
    uint32_t *words, *pairs;
    uint32_t bytes[256], ascii[128], added_starts[257];
    size_t word_mask, pair_mask;
    int profile;
    uint64_t *cut_pairs;
    uint32_t *cut_table, cut_count;
    size_t cut_mask, cut_capacity;
    MemoEntry *memo;
    unsigned char *memo_keys;
    uint32_t *memo_ids, *memo_table;
    size_t memo_mask;
    uint32_t memo_count, memo_keys_used, memo_ids_used;
} Bpe;

typedef struct {
    const unsigned char *end;
    unsigned char flags;
} Character;

typedef struct {
    uint32_t id, rank;
} Symbol;

typedef struct {
    uint32_t id, prev, next;
} MergeNode;

typedef struct {
    uint64_t *tree;
    size_t capacity;
} MergeScratch;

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
    PyMem_Free(bpe->cut_pairs);
    PyMem_Free(bpe->cut_table);
    PyMem_Free(bpe->memo);
    PyMem_Free(bpe->memo_keys);
    PyMem_Free(bpe->memo_ids);
    PyMem_Free(bpe->memo_table);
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

static int index_alphabet(Bpe *bpe) {
    const unsigned char hex[] = "0123456789ABCDEF";
    for (unsigned int byte = 0; byte < 256; byte++) {
        unsigned char escaped[] = {'<', '0', 'x', hex[byte >> 4], hex[byte & 15], '>'};
        unsigned char key = (unsigned char)byte;
        bpe->bytes[byte] = bpe->profile == SENTENCEPIECE ?
            word_at(bpe, escaped, sizeof(escaped)) : word_at(bpe, &key, 1);
        if (bpe->bytes[byte] == UINT32_MAX)
            return -1;
    }
    if (bpe->profile == SENTENCEPIECE) {
        for (unsigned int byte = 0; byte < 128; byte++) {
            unsigned char key = (unsigned char)byte;
            uint32_t id = word_at(bpe, &key, 1);
            bpe->ascii[byte] = id == UINT32_MAX ? bpe->bytes[byte] : id;
        }
        bpe->ascii[' '] = word_at(bpe, (const unsigned char *)"\xE2\x96\x81", 3);
        if (bpe->ascii[' '] == UINT32_MAX)
            return -1;
    }
    return 0;
}

static size_t code_point_length(unsigned char first) {
    if (first < 0x80)
        return 1;
    if (first < 0xC0)
        return 0;
    if (first < 0xE0)
        return 2;
    if (first < 0xF0)
        return 3;
    return first < 0xF8 ? 4 : 0;
}

static size_t cut_slot(const Bpe *bpe, uint64_t key) {
    size_t slot = (size_t)(key ^ (key >> 32)) * UINT64_C(0x9e3779b97f4a7c15);
    slot = (slot ^ (slot >> 29)) & bpe->cut_mask;
    while (bpe->cut_table[slot] && bpe->cut_pairs[bpe->cut_table[slot] - 1] != key)
        slot = (slot + 1) & bpe->cut_mask;
    return slot;
}

static int cut_insert(Bpe *bpe, uint64_t key) {
    if ((size_t)bpe->cut_count >= (bpe->cut_mask + 1) / 2) {
        size_t capacity = 2 * (bpe->cut_mask + 1);
        if (capacity < bpe->cut_mask + 1 || capacity > SIZE_MAX / sizeof(*bpe->cut_table)) {
            PyErr_NoMemory();
            return -1;
        }
        uint32_t *table = PyMem_Calloc(capacity, sizeof(*table));
        if (!table)
            return -1;
        PyMem_Free(bpe->cut_table);
        bpe->cut_table = table;
        bpe->cut_mask = capacity - 1;
        for (uint32_t index = 0; index < bpe->cut_count; index++)
            bpe->cut_table[cut_slot(bpe, bpe->cut_pairs[index])] = index + 1;
    }
    if (bpe->cut_count == bpe->cut_capacity) {
        size_t capacity = bpe->cut_capacity ? 2 * bpe->cut_capacity : 1 << 12;
        if (capacity < bpe->cut_capacity || capacity > SIZE_MAX / sizeof(*bpe->cut_pairs)) {
            PyErr_NoMemory();
            return -1;
        }
        uint64_t *keys = PyMem_Realloc(bpe->cut_pairs, capacity * sizeof(*keys));
        if (!keys)
            return -1;
        bpe->cut_pairs = keys;
        bpe->cut_capacity = capacity;
    }
    size_t slot = cut_slot(bpe, key);
    if (bpe->cut_table[slot])
        return 0;
    bpe->cut_pairs[bpe->cut_count] = key;
    bpe->cut_table[slot] = ++bpe->cut_count;
    return 0;
}

/* The boundary between two directly seeded single-code-point symbols can never be crossed when no
   vocabulary token holds the pair: a token that crossed it would contain both characters adjacently,
   because a token's text is the characters it covers under the pipeline's only normalizer (ASCII space
   -> U+2581).  Index the pairs the caller derived from the vocabulary, so the runtime test is one hash
   probe. */
static int index_cuts(Bpe *bpe, const unsigned char *pairs, size_t size, uint32_t vocab_count) {
    bpe->cut_table = PyMem_Calloc(1 << 12, sizeof(*bpe->cut_table));
    if (!bpe->cut_table) {
        PyErr_NoMemory();
        return -1;
    }
    bpe->cut_mask = (1 << 12) - 1;
    for (size_t index = 0; index < size / 8; index++) {
        uint32_t left = read_u32(pairs, index * 2), right = read_u32(pairs, index * 2 + 1);
        if (left >= vocab_count || right >= vocab_count)
            goto invalid;
        if (cut_insert(bpe, ((uint64_t)left << 32) | right) < 0)
            return -1;
    }
    return 0;
invalid:
    PyErr_SetString(PyExc_ValueError, "Invalid native BPE cut pairs");
    return -1;
}

static PyObject *build(PyObject *Py_UNUSED(self), PyObject *args) {
    const unsigned char *offsets, *vocab, *merges, *cuts, *classes, *added_offsets, *added_tokens;
    Py_ssize_t offset_size, vocab_size, merge_size, cut_size, class_size, added_offset_size, added_size;
    int profile;
    if (!PyArg_ParseTuple(args, "y#y#y#y#y#y#y#i", &offsets, &offset_size, &vocab, &vocab_size,
                         &merges, &merge_size, &cuts, &cut_size, &classes, &class_size, &added_offsets,
                         &added_offset_size, &added_tokens, &added_size, &profile))
        return NULL;
    if (profile < TEKKEN || profile > SENTENCEPIECE ||
        offset_size < 4 || offset_size % 4 || merge_size % 12 || cut_size % 8 ||
        (profile != SENTENCEPIECE && cut_size) ||
        class_size != (profile == SENTENCEPIECE ? 0 : 0x110000) ||
        added_offset_size < 4 || added_offset_size % 4 || added_offset_size / 4 >= UINT32_MAX ||
        offset_size / 4 >= UINT32_MAX || merge_size / 12 >= UINT32_MAX) {
        PyErr_SetString(PyExc_ValueError, "Invalid native BPE tables");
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
    bpe->profile = profile;
    if (index_added_tokens(bpe, (uint32_t)(added_offset_size / 4 - 1), (size_t)added_size) < 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid native BPE added-token table");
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
    if (index_alphabet(bpe) < 0)
        goto invalid;
    if (profile == SENTENCEPIECE && index_cuts(bpe, cuts, (size_t)cut_size, vocab_count) < 0)
        goto fail;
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
    PyErr_SetString(PyExc_ValueError, "Invalid native BPE vocabulary or merges");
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

static inline uint64_t min_key(uint64_t a, uint64_t b) {
    return a < b ? a : b;
}

static inline uint64_t merge_key(const Bpe *bpe, const MergeNode *nodes, uint32_t left, uint32_t right) {
    if (right == UINT32_MAX)
        return UINT64_MAX;
    uint32_t rank = bpe->pairs[pair_slot(bpe, nodes[left].id, nodes[right].id)];
    return rank ? ((uint64_t)rank << 32) | left : UINT64_MAX;
}

static void set_merge_key(uint64_t *tree, size_t pos, uint64_t key) {
    while (tree[pos] != key) {
        tree[pos] = key;
        if (pos == 1)
            break;
        key = min_key(key, tree[pos ^ 1]);
        pos /= 2;
    }
}

/* The piece memo: piece bytes -> the token ids the merge produced, bounded per process.  Text repeats
   pieces (words, short lines), so a repeated piece costs one hash probe instead of one merge. */
static size_t memo_slot(const Bpe *bpe, const unsigned char *key, uint32_t length) {
    size_t slot = word_hash(key, length) & bpe->memo_mask;
    while (bpe->memo_table[slot]) {
        const MemoEntry *entry = &bpe->memo[bpe->memo_table[slot] - 1];
        if (entry->key_length == length && !memcmp(bpe->memo_keys + entry->key_start, key, length))
            break;
        slot = (slot + 1) & bpe->memo_mask;
    }
    return slot;
}

static int memo_alloc(Bpe *bpe) {
    bpe->memo = PyMem_Malloc(MEMO_ENTRIES * sizeof(*bpe->memo));
    bpe->memo_keys = PyMem_Malloc(MEMO_KEY_BYTES);
    bpe->memo_ids = PyMem_Malloc(MEMO_ID_SLOTS * sizeof(*bpe->memo_ids));
    bpe->memo_table = PyMem_Calloc(MEMO_SLOTS, sizeof(*bpe->memo_table));
    if (!bpe->memo || !bpe->memo_keys || !bpe->memo_ids || !bpe->memo_table) {
        PyMem_Free(bpe->memo);
        PyMem_Free(bpe->memo_keys);
        PyMem_Free(bpe->memo_ids);
        PyMem_Free(bpe->memo_table);
        bpe->memo = NULL;
        bpe->memo_keys = NULL;
        bpe->memo_ids = NULL;
        bpe->memo_table = NULL;
        PyErr_NoMemory();
        return -1;
    }
    bpe->memo_mask = MEMO_SLOTS - 1;
    return 0;
}

/* Merge one piece's seeded symbols in rank order, writing the surviving ids in text order. */
static int merge_piece(const Bpe *bpe, MergeNode *nodes, uint32_t count, uint32_t *ids, uint64_t *tree) {
    if (!count)
        return 0;
    if (count == 1) {
        ids[0] = nodes[0].id;
        return 1;
    }
    size_t leaf = count;
    for (uint32_t i = 0; i + 1 < count; i++) {
        nodes[i].prev = i - 1;
        nodes[i].next = i + 1;
        tree[leaf + i] = merge_key(bpe, nodes, i, i + 1);
    }
    nodes[count - 1].prev = count - 2;
    nodes[count - 1].next = UINT32_MAX;
    tree[2 * leaf - 1] = UINT64_MAX;
    for (size_t i = leaf - 1; i > 0; i--)
        tree[i] = min_key(tree[2 * i], tree[2 * i + 1]);
    while (tree[1] != UINT64_MAX) {
        uint64_t best = tree[1];
        uint32_t left = (uint32_t)best, rank = (uint32_t)(best >> 32);
        uint32_t right = nodes[left].next, after = nodes[right].next;
        nodes[left].id = read_u32(bpe->merges, (size_t)(rank - 1) * 3 + 2);
        nodes[left].next = after;
        if (after != UINT32_MAX)
            nodes[after].prev = left;
        uint32_t prev = nodes[left].prev;
        set_merge_key(tree, leaf + right, UINT64_MAX);
        if (prev != UINT32_MAX)
            set_merge_key(tree, leaf + prev, merge_key(bpe, nodes, prev, left));
        set_merge_key(tree, leaf + left, merge_key(bpe, nodes, left, after));
        count--;
    }
    uint32_t index = 0;
    for (uint32_t i = 0; i != UINT32_MAX; i = nodes[i].next)
        ids[index++] = nodes[i].id;
    return (int)index;
}

/* Encode one piece: a memo hit copies its ids, a miss merges the seeded symbols and remembers the piece. */
static int emit_piece(Bpe *bpe, const unsigned char *start, const unsigned char *end, MergeNode *nodes,
                      uint32_t count, uint32_t *ids, uint64_t *tree, PyObject *output) {
    uint32_t length = (uint32_t)(end - start);
    if (!count)
        return 0;
    size_t slot = memo_slot(bpe, start, length);
    if (bpe->memo_table[slot]) {
        const MemoEntry *entry = &bpe->memo[bpe->memo_table[slot] - 1];
        for (uint32_t i = 0; i < entry->id_count; i++)
            if (append_id(output, bpe->memo_ids[entry->id_start + i]) < 0)
                return -1;
        return 0;
    }
    int produced = merge_piece(bpe, nodes, count, ids, tree);
    if (produced < 0)
        return -1;
    for (int i = 0; i < produced; i++)
        if (append_id(output, ids[i]) < 0)
            return -1;
    size_t key_room = bpe->memo_keys_used <= MEMO_KEY_BYTES ? MEMO_KEY_BYTES - bpe->memo_keys_used : 0;
    size_t id_room = bpe->memo_ids_used <= MEMO_ID_SLOTS ? MEMO_ID_SLOTS - bpe->memo_ids_used : 0;
    if (bpe->memo_count < MEMO_ENTRIES && (size_t)length <= key_room && (size_t)produced <= id_room) {
        MemoEntry *entry = &bpe->memo[bpe->memo_count];
        entry->key_start = bpe->memo_keys_used;
        entry->key_length = length;
        memcpy(bpe->memo_keys + bpe->memo_keys_used, start, length);
        bpe->memo_keys_used += length;
        entry->id_start = bpe->memo_ids_used;
        entry->id_count = (uint32_t)produced;
        memcpy(bpe->memo_ids + bpe->memo_ids_used, ids, (size_t)produced * sizeof(*ids));
        bpe->memo_ids_used += (uint32_t)produced;
        bpe->memo_table[slot] = ++bpe->memo_count;
    }
    return 0;
}

static PyObject *encode_sentencepiece(Bpe *bpe, const unsigned char *text, size_t length,
                                      MergeScratch *scratch) {
    if (!length)
        return PyList_New(0);
    if (length >= UINT32_MAX ||
        length > SIZE_MAX / (2 * sizeof(uint64_t) + sizeof(uint32_t) + sizeof(MergeNode)))
        Py_RETURN_NONE;
    if (length > scratch->capacity) {
        uint64_t *tree = PyMem_Realloc(scratch->tree,
                                       length * (2 * sizeof(uint64_t) + sizeof(uint32_t) + sizeof(MergeNode)));
        if (!tree)
            return PyErr_NoMemory();
        scratch->tree = tree;
        scratch->capacity = length;
    }
    if (!bpe->memo_table && memo_alloc(bpe) < 0)
        return NULL;
    size_t capacity = scratch->capacity;
    uint64_t *tree = scratch->tree;
    uint32_t *ids = (uint32_t *)(tree + 2 * capacity);
    MergeNode *nodes = (MergeNode *)(ids + capacity);
    PyObject *output = PyList_New(0);
    if (!output)
        return NULL;
    // Python's UTF-8 export is valid. ASCII space is replaced by ▁ before symbol lookup. A boundary with
    // no table entry separates two pieces that no token can span, so cutting there is exact.
    const unsigned char *limit = text + length, *start = text;
    uint32_t count = 0, previous = UINT32_MAX;
    int previous_direct = 0;
    for (const unsigned char *cursor = text; cursor < limit;) {
        const unsigned char *symbol = cursor;
        uint32_t id;
        int direct;
        unsigned char first = *cursor;
        if (first < 0x80) {
            id = bpe->ascii[first];
            // A byte-fallback symbol is not a character token, so no token can be cut away from it.
            direct = id != bpe->bytes[first];
            cursor++;
        } else {
            size_t width = code_point_length(first);
            if (!width)
                width = 1;
            if ((id = word_at(bpe, cursor, width)) == UINT32_MAX) {
                // All byte IDs were checked at build time, so HF's fused unknown path is unreachable.
                for (const unsigned char *end = cursor + width; cursor < end; cursor++)
                    nodes[count++].id = bpe->bytes[*cursor];
                // A byte run is never cut away from the symbol after it.
                previous = UINT32_MAX;
                previous_direct = 0;
                continue;
            }
            direct = 1;
            cursor += width;
        }
        if (previous_direct && direct &&
            !bpe->cut_table[cut_slot(bpe, ((uint64_t)previous << 32) | id)]) {
            if (emit_piece(bpe, start, symbol, nodes, count, ids, tree, output) < 0)
                goto fail;
            start = symbol;
            count = 0;
            previous = UINT32_MAX;
            previous_direct = 0;
        }
        nodes[count++].id = id;
        previous = id;
        previous_direct = direct;
    }
    if (emit_piece(bpe, start, limit, nodes, count, ids, tree, output) < 0)
        goto fail;
    return output;
fail:
    Py_DECREF(output);
    return NULL;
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
                return bpe->profile == O200K ? contraction_end(end, limit) : end;
        }
        const unsigned char *end = word_end(bpe, start, limit, need_lower);
        if (!end)
            return NULL;
        if (end > start)
            return bpe->profile == O200K ? contraction_end(end, limit) : end;
    }
    if (first.flags & NUMBER) {
        const unsigned char *end = first.end;
        for (int count = 1; bpe->profile == O200K && count < 3 && end < limit; count++) {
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

static PyObject *encode_document(Bpe *bpe, PyObject *text_obj, MergeScratch *scratch) {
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
    if (bpe->profile == SENTENCEPIECE)
        return encode_sentencepiece(bpe, text, (size_t)size, scratch);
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

static PyObject *encode(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *capsule, *texts;
    if (!PyArg_ParseTuple(args, "OO!", &capsule, &PyList_Type, &texts))
        return NULL;
    Bpe *bpe = PyCapsule_GetPointer(capsule, "_halo_packed_bpe");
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
    MergeScratch scratch = {0};
    for (Py_ssize_t i = 0; i < size; i++) {
        PyObject *text = PyList_GetItem(texts, i);
        if (!text)
            goto fail;
        Py_INCREF(text);
        PyObject *ids = encode_document(bpe, text, &scratch);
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
    PyMem_Free(scratch.tree);
    return Py_BuildValue("NN", output, declined);

fail:
    PyMem_Free(scratch.tree);
    Py_DECREF(output);
    Py_DECREF(declined);
    return NULL;
}

static PyMethodDef methods[] = {
    {"build", build, METH_VARARGS, NULL},
    {"encode", encode, METH_VARARGS, NULL},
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
