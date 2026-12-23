/*
 * qh-fast (C11, zero external libraries)
 * Cross-platform native trigram Bloom index, fast literal search, symbol map,
 * and symbol impact analyzer for qwen-llama-harness.
 *
 * Build:
 *   Linux/macOS: gcc -O3 -std=c11 -Wall -Wextra -o qh-fast native/qh_fast.c
 *   Windows:     gcc -O3 -std=c11 -Wall -Wextra -o qh-fast.exe native/qh_fast.c
 */
#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef _WIN32
#include <windows.h>
#include <process.h>
#define QH_GETPID() ((unsigned long)_getpid())
#else
#include <unistd.h>
#define QH_GETPID() ((unsigned long)getpid())
#endif

#define QH_VERSION "3.5.0"
#define QH_MAGIC "QHIXC002"
#define QH_MAGIC_ALT "QHIXR002"
#define QH_FMT_VER 2u
#define QH_MAX_FILE_BYTES (1048576u)
#define QH_MAX_SYMS 24
#define QH_MAX_SIG_LEN 90
#define QH_BLOOM_BYTES 256
#define QH_MAX_HITS_DEFAULT 50
#define QH_MAX_IMPACT_HITS 250
#define QH_MAX_SYMS_QUERY 12
#define QH_MAX_FILES_CAP 65536

static inline uint8_t ascii_low(uint8_t c) {
    return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c;
}

static inline int is_ident(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}

static void trim_utf8_cap(const char *src, size_t len, size_t cap, char *dst) {
    if (len > cap) {
        size_t n = cap;
        while (n > 0 && (((unsigned char)src[n]) & 0xC0u) == 0x80u) {
            n--;
        }
        len = n;
    }
    memcpy(dst, src, len);
    dst[len] = '\0';
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) {
        fprintf(stderr, "qh-fast: out of memory\n");
        exit(2);
    }
    return p;
}

static void *xrealloc(void *ptr, size_t n) {
    void *p = realloc(ptr, n ? n : 1);
    if (!p) {
        fprintf(stderr, "qh-fast: out of memory\n");
        exit(2);
    }
    return p;
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s);
    char *p = (char *)xmalloc(n + 1);
    memcpy(p, s, n + 1);
    return p;
}

static void write_u16_le(FILE *f, uint16_t v) {
    uint8_t b[2] = {(uint8_t)(v & 0xFFu), (uint8_t)((v >> 8) & 0xFFu)};
    fwrite(b, 1, 2, f);
}

static void write_u32_le(FILE *f, uint32_t v) {
    uint8_t b[4] = {
        (uint8_t)(v & 0xFFu), (uint8_t)((v >> 8) & 0xFFu),
        (uint8_t)((v >> 16) & 0xFFu), (uint8_t)((v >> 24) & 0xFFu),
    };
    fwrite(b, 1, 4, f);
}

static void write_u64_le(FILE *f, uint64_t v) {
    uint8_t b[8];
    for (int i = 0; i < 8; i++) {
        b[i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
    }
    fwrite(b, 1, 8, f);
}

static int read_u16_le(FILE *f, uint16_t *out) {
    uint8_t b[2];
    if (fread(b, 1, 2, f) != 2) return 0;
    *out = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
    return 1;
}

static int read_u32_le(FILE *f, uint32_t *out) {
    uint8_t b[4];
    if (fread(b, 1, 4, f) != 4) return 0;
    *out = (uint32_t)b[0] | ((uint32_t)b[1] << 8) |
           ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    return 1;
}

static int read_u64_le(FILE *f, uint64_t *out) {
    uint8_t b[8];
    if (fread(b, 1, 8, f) != 8) return 0;
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) {
        v |= ((uint64_t)b[i]) << (i * 8);
    }
    *out = v;
    return 1;
}

static inline void bloom_add_trigram(uint8_t bloom[QH_BLOOM_BYTES],
                                     uint8_t b0, uint8_t b1, uint8_t b2) {
    uint32_t x0 = ascii_low(b0), x1 = ascii_low(b1), x2 = ascii_low(b2);
    uint32_t h1 = ((x0 * 31337u) ^ (x1 * 1009u) ^ x2) & 2047u;
    uint32_t h2 = ((x0 * 65599u) + (x1 * 257u) + (x2 * 17u)) & 2047u;
    bloom[h1 >> 3] |= (uint8_t)(1u << (h1 & 7u));
    bloom[h2 >> 3] |= (uint8_t)(1u << (h2 & 7u));
}

static int bloom_may_contain(const uint8_t bloom[QH_BLOOM_BYTES],
                             const uint8_t *needle, size_t len) {
    if (len < 3) return 1;
    for (size_t i = 0; i + 2 < len; i++) {
        uint32_t x0 = ascii_low(needle[i]);
        uint32_t x1 = ascii_low(needle[i + 1]);
        uint32_t x2 = ascii_low(needle[i + 2]);
        uint32_t h1 = ((x0 * 31337u) ^ (x1 * 1009u) ^ x2) & 2047u;
        uint32_t h2 = ((x0 * 65599u) + (x1 * 257u) + (x2 * 17u)) & 2047u;
        if (!(bloom[h1 >> 3] & (uint8_t)(1u << (h1 & 7u)))) return 0;
        if (!(bloom[h2 >> 3] & (uint8_t)(1u << (h2 & 7u)))) return 0;
    }
    return 1;
}

static int is_skip_dir(const char *name) {
    static const char *const skips[] = {
        ".", "..", ".git", "target", "node_modules", "__pycache__",
        ".venv", "dist", "build", ".qwen-harness", NULL,
    };
    for (int i = 0; skips[i]; i++) {
        if (strcmp(name, skips[i]) == 0) return 1;
    }
    return 0;
}

static int is_source_ext(const char *rel) {
    const char *dot = strrchr(rel, '.');
    if (!dot) return 0;
    static const char *const exts[] = {
        ".py", ".rs", ".ts", ".tsx", ".js", ".jsx", ".go",
        ".c", ".h", ".cpp", ".hpp", ".java", ".kt", ".lean", NULL,
    };
    char low[16];
    size_t n = strlen(dot);
    if (n >= sizeof(low)) return 0;
    for (size_t i = 0; i <= n; i++) low[i] = (char)ascii_low((uint8_t)dot[i]);
    for (int i = 0; exts[i]; i++) {
        if (strcmp(low, exts[i]) == 0) return 1;
    }
    return 0;
}

static int glob_match_impl(const char *pat, const char *str) {
    const char *star_p = NULL;
    const char *star_s = NULL;
    while (*str) {
        if (*pat == '?' || (*pat && ascii_low((uint8_t)*pat) == ascii_low((uint8_t)*str))) {
            pat++;
            str++;
        } else if (*pat == '*') {
            while (*pat == '*') pat++;
            if (!*pat) return 1;
            star_p = pat;
            star_s = str;
        } else if (star_p) {
            star_s++;
            str = star_s;
            pat = star_p;
        } else {
            return 0;
        }
    }
    while (*pat == '*') pat++;
    return *pat == '\0';
}

static int match_glob(const char *glob, const char *rel) {
    if (!glob || glob[0] == '\0' || strcmp(glob, "*") == 0) return 1;
    if (glob_match_impl(glob, rel)) return 1;
    const char *slash = strrchr(rel, '/');
    const char *base = slash ? slash + 1 : rel;
    return glob_match_impl(glob, base);
}

static const uint8_t *find_substr(const uint8_t *hay, size_t hlen,
                                  const uint8_t *ndl, size_t nlen, int icase) {
    if (nlen == 0 || nlen > hlen) return NULL;
    uint8_t first = icase ? ascii_low(ndl[0]) : ndl[0];
    size_t limit = hlen - nlen;
    for (size_t i = 0; i <= limit; i++) {
        uint8_t c = icase ? ascii_low(hay[i]) : hay[i];
        if (c != first) continue;
        size_t j = 1;
        while (j < nlen) {
            uint8_t hc = icase ? ascii_low(hay[i + j]) : hay[i + j];
            uint8_t nc = icase ? ascii_low(ndl[j]) : ndl[j];
            if (hc != nc) break;
            j++;
        }
        if (j == nlen) return hay + i;
    }
    return NULL;
}

static int contains_word_bound(const char *line, size_t len, const char *tok, size_t tlen) {
    if (tlen == 0 || tlen > len) return 0;
    const uint8_t *hay = (const uint8_t *)line;
    const uint8_t *ndl = (const uint8_t *)tok;
    size_t pos = 0;
    while (pos + tlen <= len) {
        const uint8_t *m = find_substr(hay + pos, len - pos, ndl, tlen, 0);
        if (!m) return 0;
        size_t off = (size_t)(m - hay);
        int left_ok = (off == 0) || !is_ident(hay[off - 1]);
        int right_ok = (off + tlen == len) || !is_ident(hay[off + tlen]);
        if (left_ok && right_ok) return 1;
        pos = off + 1;
    }
    return 0;
}

static int skip_ws(const char *s, size_t len, size_t *pos) {
    size_t start = *pos;
    while (*pos < len && (s[*pos] == ' ' || s[*pos] == '\t')) (*pos)++;
    return *pos > start;
}

static int match_kw(const char *s, size_t len, size_t *pos, const char *kw) {
    size_t klen = strlen(kw);
    if (*pos + klen > len) return 0;
    if (memcmp(s + *pos, kw, klen) != 0) return 0;
    if (*pos + klen < len && is_ident((uint8_t)s[*pos + klen])) return 0;
    *pos += klen;
    return 1;
}

static int is_def_line(const char *line, size_t len, char *name_out, size_t name_cap) {
    size_t p = 0;
    skip_ws(line, len, &p);
    if (match_kw(line, len, &p, "pub")) {
        if (p < len && line[p] == '(') {
            while (p < len && line[p] != ')') p++;
            if (p < len) p++;
        }
        skip_ws(line, len, &p);
    }
    if (match_kw(line, len, &p, "export")) {
        skip_ws(line, len, &p);
    }
    if (match_kw(line, len, &p, "async")) {
        skip_ws(line, len, &p);
    }
    static const char *const kws[] = {
        "fn", "struct", "enum", "trait", "impl", "type", "class",
        "def", "func", "interface", "function", "theorem", "lemma",
        "structure", "inductive", NULL,
    };
    int matched = 0;
    for (int i = 0; kws[i]; i++) {
        size_t save = p;
        if (match_kw(line, len, &p, kws[i])) {
            matched = 1;
            break;
        }
        p = save;
    }
    if (!matched) return 0;
    if (!skip_ws(line, len, &p)) return 0;
    if (p >= len) return 0;
    uint8_t c0 = (uint8_t)line[p];
    if (!((c0 >= 'a' && c0 <= 'z') || (c0 >= 'A' && c0 <= 'Z') || c0 == '_')) return 0;
    size_t start = p;
    while (p < len && is_ident((uint8_t)line[p])) p++;
    if (name_out && name_cap > 0) {
        size_t n = p - start;
        if (n >= name_cap) n = name_cap - 1;
        memcpy(name_out, line + start, n);
        name_out[n] = '\0';
    }
    return 1;
}

typedef struct {
    char *rel;
    uint32_t size;
    int64_t mtime_sec;
} WalkItem;

typedef struct {
    WalkItem *items;
    size_t count;
    size_t cap;
    int64_t max_mtime;
    uint64_t total_size;
} WalkList;

static int cmp_walk_item(const void *a, const void *b) {
    return strcmp(((const WalkItem *)a)->rel, ((const WalkItem *)b)->rel);
}

static void walk_dir(const char *root, const char *rel_prefix, WalkList *list) {
    if (list->count >= QH_MAX_FILES_CAP) return;
    size_t dir_len = strlen(root) + strlen(rel_prefix) + 4;
    char *dir_path = (char *)xmalloc(dir_len);
    if (rel_prefix[0] == '\0') {
        snprintf(dir_path, dir_len, "%s", root);
    } else {
        snprintf(dir_path, dir_len, "%s/%s", root, rel_prefix);
    }
    DIR *dp = opendir(dir_path);
    if (!dp) {
        free(dir_path);
        return;
    }
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (list->count >= QH_MAX_FILES_CAP) break;
        const char *name = de->d_name;
        if (is_skip_dir(name)) continue;
        size_t rlen = strlen(rel_prefix) + strlen(name) + 3;
        char *rel = (char *)xmalloc(rlen);
        if (rel_prefix[0] == '\0') {
            snprintf(rel, rlen, "%s", name);
        } else {
            snprintf(rel, rlen, "%s/%s", rel_prefix, name);
        }
        size_t flen = strlen(root) + strlen(rel) + 3;
        char *full = (char *)xmalloc(flen);
        snprintf(full, flen, "%s/%s", root, rel);
        struct stat st;
        if (stat(full, &st) == 0) {
            if (S_ISDIR(st.st_mode)) {
                walk_dir(root, rel, list);
            } else if (S_ISREG(st.st_mode) && st.st_size >= 0 &&
                       (uint64_t)st.st_size <= QH_MAX_FILE_BYTES) {
                if (list->count == list->cap) {
                    list->cap = list->cap ? list->cap * 2 : 256;
                    list->items = (WalkItem *)xrealloc(list->items, list->cap * sizeof(WalkItem));
                }
                int64_t mt = (int64_t)st.st_mtime;
                uint64_t sz = (uint64_t)st.st_size;
                list->items[list->count].rel = rel;
                list->items[list->count].size = (uint32_t)sz;
                list->items[list->count].mtime_sec = mt;
                list->count++;
                if (mt > list->max_mtime) list->max_mtime = mt;
                list->total_size += sz;
                rel = NULL;
            }
        }
        free(full);
        free(rel);
    }
    closedir(dp);
    free(dir_path);
}

static void free_walk_list(WalkList *list) {
    for (size_t i = 0; i < list->count; i++) free(list->items[i].rel);
    free(list->items);
    memset(list, 0, sizeof(*list));
}

typedef struct {
    char *rel;
    uint32_t size;
    int64_t mtime_sec;
    uint8_t bloom[QH_BLOOM_BYTES];
    uint16_t sym_count;
    char **syms;
} IndexEntry;

typedef struct {
    uint32_t file_count;
    int64_t max_mtime;
    uint64_t total_size;
    IndexEntry *entries;
} IndexData;

static void free_index(IndexData *idx) {
    for (uint32_t i = 0; i < idx->file_count; i++) {
        free(idx->entries[i].rel);
        for (uint16_t j = 0; j < idx->entries[i].sym_count; j++) {
            free(idx->entries[i].syms[j]);
        }
        free(idx->entries[i].syms);
    }
    free(idx->entries);
    memset(idx, 0, sizeof(*idx));
}

static int read_index_header(const char *path, uint32_t *fc, uint32_t *wc,
                             int64_t *mm, uint64_t *ts) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    char magic[9] = {0};
    uint32_t ver = 0;
    uint64_t mm_u = 0;
    int ok = (fread(magic, 1, 8, f) == 8) &&
             (memcmp(magic, QH_MAGIC, 8) == 0 || memcmp(magic, QH_MAGIC_ALT, 8) == 0) &&
             read_u32_le(f, &ver) && ver == QH_FMT_VER &&
             read_u32_le(f, fc) && read_u32_le(f, wc) &&
             read_u64_le(f, &mm_u) && read_u64_le(f, ts);
    fclose(f);
    if (ok) *mm = (int64_t)mm_u;
    return ok;
}

static int load_index(const char *path, IndexData *idx) {
    memset(idx, 0, sizeof(*idx));
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    char magic[9] = {0};
    uint32_t ver = 0, fc = 0, wc = 0;
    uint64_t mm_u = 0, ts = 0;
    if (fread(magic, 1, 8, f) != 8 ||
        (memcmp(magic, QH_MAGIC, 8) != 0 && memcmp(magic, QH_MAGIC_ALT, 8) != 0) ||
        !read_u32_le(f, &ver) || ver != QH_FMT_VER ||
        !read_u32_le(f, &fc) || !read_u32_le(f, &wc) ||
        !read_u64_le(f, &mm_u) || !read_u64_le(f, &ts) ||
        fc > QH_MAX_FILES_CAP) {
        fclose(f);
        return 0;
    }
    (void)wc;
    idx->file_count = fc;
    idx->max_mtime = (int64_t)mm_u;
    idx->total_size = ts;
    idx->entries = (IndexEntry *)calloc(fc ? fc : 1, sizeof(IndexEntry));
    if (!idx->entries) {
        fclose(f);
        return 0;
    }
    for (uint32_t i = 0; i < fc; i++) {
        uint16_t rlen = 0, sc = 0;
        uint64_t mt_u = 0;
        if (!read_u16_le(f, &rlen)) goto fail;
        char *rel = (char *)xmalloc((size_t)rlen + 1);
        if (fread(rel, 1, rlen, f) != rlen) {
            free(rel);
            goto fail;
        }
        rel[rlen] = '\0';
        idx->entries[i].rel = rel;
        if (!read_u32_le(f, &idx->entries[i].size) ||
            !read_u64_le(f, &mt_u) ||
            fread(idx->entries[i].bloom, 1, QH_BLOOM_BYTES, f) != QH_BLOOM_BYTES ||
            !read_u16_le(f, &sc) || sc > QH_MAX_SYMS) {
            goto fail;
        }
        idx->entries[i].mtime_sec = (int64_t)mt_u;
        idx->entries[i].sym_count = sc;
        if (sc > 0) {
            idx->entries[i].syms = (char **)calloc(sc, sizeof(char *));
            if (!idx->entries[i].syms) goto fail;
            for (uint16_t j = 0; j < sc; j++) {
                uint16_t slen = 0;
                if (!read_u16_le(f, &slen)) goto fail;
                char *s = (char *)xmalloc((size_t)slen + 1);
                if (fread(s, 1, slen, f) != slen) {
                    free(s);
                    goto fail;
                }
                s[slen] = '\0';
                idx->entries[i].syms[j] = s;
            }
        }
    }
    fclose(f);
    return 1;
fail:
    fclose(f);
    free_index(idx);
    return 0;
}

static uint8_t *read_entire_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz < 0 || (uint64_t)sz > QH_MAX_FILE_BYTES) {
        fclose(f);
        return NULL;
    }
    rewind(f);
    uint8_t *buf = (uint8_t *)xmalloc((size_t)sz + 1);
    size_t n = (sz > 0) ? fread(buf, 1, (size_t)sz, f) : 0;
    fclose(f);
    buf[n] = '\0';
    *out_len = n;
    return buf;
}

static int atomic_replace_file(const char *tmp_path, const char *dst_path) {
#ifdef _WIN32
    if (MoveFileExA(tmp_path, dst_path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        return 0;
    }
    remove(tmp_path);
    return -1;
#else
    if (rename(tmp_path, dst_path) == 0) return 0;
    remove(tmp_path);
    return -1;
#endif
}

static int build_index(const char *root, const char *index_path, int force_info) {
    WalkList wl;
    memset(&wl, 0, sizeof(wl));
    walk_dir(root, "", &wl);
    uint32_t old_fc = 0, old_wc = 0;
    int64_t old_mm = 0;
    uint64_t old_ts = 0;
    if (read_index_header(index_path, &old_fc, &old_wc, &old_mm, &old_ts) &&
        old_wc == (uint32_t)wl.count && old_mm == wl.max_mtime && old_ts == wl.total_size) {
        if (force_info) {
            printf("cached %u\n", old_fc);
        }
        free_walk_list(&wl);
        return 0;
    }
    if (wl.count > 1) {
        qsort(wl.items, wl.count, sizeof(WalkItem), cmp_walk_item);
    }

    size_t tmp_cap = strlen(index_path) + 64;
    char *tmp_path = (char *)xmalloc(tmp_cap);
    snprintf(tmp_path, tmp_cap, "%s.tmp.%lu", index_path, QH_GETPID());
    FILE *out = fopen(tmp_path, "wb");
    if (!out) {
        fprintf(stderr, "qh-fast: cannot write index %s: %s\n", tmp_path, strerror(errno));
        free(tmp_path);
        free_walk_list(&wl);
        return 1;
    }

    fwrite(QH_MAGIC, 1, 8, out);
    write_u32_le(out, QH_FMT_VER);
    write_u32_le(out, 0); /* placeholder kept count */
    write_u32_le(out, (uint32_t)wl.count);
    write_u64_le(out, (uint64_t)wl.max_mtime);
    write_u64_le(out, wl.total_size);

    uint32_t kept = 0;
    for (size_t i = 0; i < wl.count; i++) {
        size_t flen = strlen(root) + strlen(wl.items[i].rel) + 4;
        char *full = (char *)xmalloc(flen);
        snprintf(full, flen, "%s/%s", root, wl.items[i].rel);
        size_t n = 0;
        uint8_t *buf = read_entire_file(full, &n);
        free(full);
        if (!buf) continue;
        size_t probe = n < 4096 ? n : 4096;
        if (memchr(buf, 0, probe) != NULL) {
            free(buf);
            continue;
        }
        size_t rlen = strlen(wl.items[i].rel);
        if (rlen > 65535) {
            free(buf);
            continue;
        }
        uint8_t bloom[QH_BLOOM_BYTES];
        memset(bloom, 0, sizeof(bloom));
        for (size_t j = 0; j + 2 < n; j++) {
            bloom_add_trigram(bloom, buf[j], buf[j + 1], buf[j + 2]);
        }
        char *syms[QH_MAX_SYMS];
        uint16_t sc = 0;
        if (is_source_ext(wl.items[i].rel)) {
            size_t pos = 0;
            uint32_t lno = 1;
            while (pos < n && sc < QH_MAX_SYMS) {
                size_t end = pos;
                while (end < n && buf[end] != '\n') end++;
                size_t lend = end;
                while (lend > pos && (buf[lend - 1] == '\r' || buf[lend - 1] == ' ' || buf[lend - 1] == '\t')) lend--;
                size_t lstart = pos;
                while (lstart < lend && (buf[lstart] == ' ' || buf[lstart] == '\t')) lstart++;
                if (lend > lstart && is_def_line((const char *)buf + lstart, lend - lstart, NULL, 0)) {
                    char clipped[QH_MAX_SIG_LEN + 1];
                    trim_utf8_cap((const char *)buf + lstart, lend - lstart, QH_MAX_SIG_LEN, clipped);
                    char entry[QH_MAX_SIG_LEN + 24];
                    snprintf(entry, sizeof(entry), ":%u %s", lno, clipped);
                    syms[sc++] = xstrdup(entry);
                }
                pos = (end < n) ? end + 1 : n;
                lno++;
            }
        }
        free(buf);

        write_u16_le(out, (uint16_t)rlen);
        fwrite(wl.items[i].rel, 1, rlen, out);
        write_u32_le(out, wl.items[i].size);
        write_u64_le(out, (uint64_t)wl.items[i].mtime_sec);
        fwrite(bloom, 1, QH_BLOOM_BYTES, out);
        write_u16_le(out, sc);
        for (uint16_t j = 0; j < sc; j++) {
            uint16_t slen = (uint16_t)strlen(syms[j]);
            write_u16_le(out, slen);
            fwrite(syms[j], 1, slen, out);
            free(syms[j]);
        }
        kept++;
    }
    fseek(out, 12, SEEK_SET);
    write_u32_le(out, kept);
    fclose(out);
    if (atomic_replace_file(tmp_path, index_path) != 0) {
        fprintf(stderr, "qh-fast: atomic replace failed\n");
        free(tmp_path);
        free_walk_list(&wl);
        return 1;
    }
    free(tmp_path);
    free_walk_list(&wl);
    if (force_info) {
        printf("indexed %u\n", kept);
    }
    return 0;
}

static int ensure_and_load(const char *root, const char *index_path, IndexData *idx) {
    if (build_index(root, index_path, 0) != 0) return 0;
    return load_index(index_path, idx);
}

static int cmd_query(const char *root, const char *index_path, const char *needle,
                     const char *glob, int max_hits, int icase) {
    if (!needle || needle[0] == '\0') {
        printf("(no matches)\n");
        return 0;
    }
    IndexData idx;
    if (!ensure_and_load(root, index_path, &idx)) return 1;
    size_t nlen = strlen(needle);
    int hits = 0;
    int truncated = 0;
    for (uint32_t i = 0; i < idx.file_count; i++) {
        IndexEntry *e = &idx.entries[i];
        if (!match_glob(glob, e->rel)) continue;
        if (!bloom_may_contain(e->bloom, (const uint8_t *)needle, nlen)) continue;
        size_t flen = strlen(root) + strlen(e->rel) + 4;
        char *full = (char *)xmalloc(flen);
        snprintf(full, flen, "%s/%s", root, e->rel);
        size_t n = 0;
        uint8_t *buf = read_entire_file(full, &n);
        free(full);
        if (!buf) continue;
        size_t pos = 0;
        uint32_t lno = 1;
        while (pos < n) {
            size_t end = pos;
            while (end < n && buf[end] != '\n') end++;
            size_t lend = (end > pos && buf[end - 1] == '\r') ? end - 1 : end;
            if (find_substr(buf + pos, lend - pos, (const uint8_t *)needle, nlen, icase)) {
                if (hits < max_hits) {
                    char clipped[201];
                    trim_utf8_cap((const char *)buf + pos, lend - pos, 200, clipped);
                    printf("%s:%u: %s\n", e->rel, lno, clipped);
                    hits++;
                } else {
                    truncated = 1;
                    break;
                }
            }
            pos = (end < n) ? end + 1 : n;
            lno++;
        }
        free(buf);
        if (truncated) break;
    }
    free_index(&idx);
    if (hits == 0) {
        printf("(no matches)\n");
    } else if (truncated || hits >= max_hits) {
        printf("(top %d)\n", max_hits);
    }
    return 0;
}

static int cmd_candidates(const char *root, const char *index_path,
                          const char *hint, const char *glob) {
    IndexData idx;
    if (!ensure_and_load(root, index_path, &idx)) return 1;
    size_t hlen = hint ? strlen(hint) : 0;
    for (uint32_t i = 0; i < idx.file_count; i++) {
        IndexEntry *e = &idx.entries[i];
        if (!match_glob(glob, e->rel)) continue;
        if (hlen >= 3 && !bloom_may_contain(e->bloom, (const uint8_t *)hint, hlen)) continue;
        printf("%s\n", e->rel);
    }
    free_index(&idx);
    return 0;
}

typedef struct {
    int score;
    uint32_t idx;
} ScoredFile;

static int cmp_scored(const void *a, const void *b) {
    const ScoredFile *sa = (const ScoredFile *)a;
    const ScoredFile *sb = (const ScoredFile *)b;
    if (sa->score != sb->score) return sb->score - sa->score;
    return (int)sa->idx - (int)sb->idx;
}

static void str_lower_copy(const char *src, char *dst, size_t cap) {
    size_t i = 0;
    while (src[i] && i + 1 < cap) {
        dst[i] = (char)ascii_low((uint8_t)src[i]);
        i++;
    }
    dst[i] = '\0';
}

static int extract_keywords(const char *query, char kws[20][64]) {
    int count = 0;
    if (!query) return 0;
    size_t len = strlen(query), pos = 0;
    while (pos < len && count < 20) {
        while (pos < len && !is_ident((uint8_t)query[pos])) pos++;
        size_t s = pos;
        while (pos < len && is_ident((uint8_t)query[pos])) pos++;
        size_t wlen = pos - s;
        if (wlen < 2) continue;
        if (wlen > 63) wlen = 63;
        char tok[64];
        for (size_t j = 0; j < wlen; j++) tok[j] = (char)ascii_low((uint8_t)query[s + j]);
        tok[wlen] = '\0';
        int dup = 0;
        for (int k = 0; k < count; k++) {
            if (strcmp(kws[k], tok) == 0) {
                dup = 1;
                break;
            }
        }
        if (!dup) memcpy(kws[count++], tok, wlen + 1);
    }
    return count;
}

static int cmd_symbols(const char *root, const char *index_path,
                       const char *query, int max_files) {
    IndexData idx;
    if (!ensure_and_load(root, index_path, &idx)) return 1;
    if (max_files < 1) max_files = 1;
    if (max_files > 80) max_files = 80;

    char kws[20][64];
    int kwc = extract_keywords(query, kws);
    ScoredFile *sc = (ScoredFile *)xmalloc((idx.file_count ? idx.file_count : 1) * sizeof(ScoredFile));
    for (uint32_t i = 0; i < idx.file_count; i++) {
        IndexEntry *e = &idx.entries[i];
        int score = 5 * (e->sym_count < 10 ? e->sym_count : 10);
        char low_rel[1024];
        str_lower_copy(e->rel, low_rel, sizeof(low_rel));
        if (strstr(low_rel, "src/") || strstr(low_rel, "lib.") ||
            strstr(low_rel, "main.") || strstr(low_rel, "mod.") ||
            strstr(low_rel, "__init__.py") || strstr(low_rel, "index.")) {
            score += 50;
        }
        size_t blob_cap = 1;
        for (uint16_t j = 0; j < e->sym_count; j++) blob_cap += strlen(e->syms[j]) + 1;
        char *blob = (char *)xmalloc(blob_cap);
        size_t bp = 0;
        for (uint16_t j = 0; j < e->sym_count; j++) {
            size_t sl = strlen(e->syms[j]);
            for (size_t k = 0; k < sl; k++) blob[bp++] = (char)ascii_low((uint8_t)e->syms[j][k]);
            blob[bp++] = ' ';
        }
        blob[bp] = '\0';
        for (int k = 0; k < kwc; k++) {
            if (strstr(low_rel, kws[k])) score += 300;
            if (strstr(blob, kws[k])) score += 200;
        }
        free(blob);
        sc[i].score = score;
        sc[i].idx = i;
    }
    if (idx.file_count > 1) qsort(sc, idx.file_count, sizeof(ScoredFile), cmp_scored);
    uint32_t picked = idx.file_count < (uint32_t)max_files ? idx.file_count : (uint32_t)max_files;
    char hdr[160];
    int hlen = snprintf(hdr, sizeof(hdr), "[Repo Map: . (%u files, top %u)]", idx.file_count, picked);
    printf("%s\n", hdr);
    size_t total_len = (size_t)(hlen > 0 ? hlen : 0);
    for (uint32_t i = 0; i < picked; i++) {
        IndexEntry *e = &idx.entries[sc[i].idx];
        char block[2048];
        size_t p = (size_t)snprintf(block, sizeof(block), "%s", e->rel);
        uint16_t show_syms = e->sym_count < 12 ? e->sym_count : 12;
        if (show_syms > 0 && p + 4 < sizeof(block)) {
            p += (size_t)snprintf(block + p, sizeof(block) - p, "\n  ");
            for (uint16_t j = 0; j < show_syms; j++) {
                if (j > 0) {
                    if (p + 4 >= sizeof(block)) break;
                    p += (size_t)snprintf(block + p, sizeof(block) - p, " | ");
                }
                size_t sl = strlen(e->syms[j]);
                if (p + sl + 1 >= sizeof(block)) break;
                memcpy(block + p, e->syms[j], sl);
                p += sl;
                block[p] = '\0';
            }
        }
        if (total_len + p + 1 > 4000) {
            printf("... (truncated)\n");
            break;
        }
        printf("%s\n", block);
        total_len += p + 1;
    }
    free(sc);
    free_index(&idx);
    return 0;
}

typedef struct {
    char **items;
    size_t count;
    size_t cap;
} StrVec;

static void vec_push(StrVec *v, const char *s) {
    if (v->count == v->cap) {
        v->cap = v->cap ? v->cap * 2 : 16;
        v->items = (char **)xrealloc(v->items, v->cap * sizeof(char *));
    }
    v->items[v->count++] = xstrdup(s);
}

static void vec_free(StrVec *v) {
    for (size_t i = 0; i < v->count; i++) free(v->items[i]);
    free(v->items);
    memset(v, 0, sizeof(*v));
}

static int parse_symbols_arg(const char *arg, char syms[QH_MAX_SYMS_QUERY][128]) {
    int count = 0;
    if (!arg) return 0;
    size_t len = strlen(arg), pos = 0;
    while (pos < len && count < QH_MAX_SYMS_QUERY) {
        while (pos < len && (arg[pos] == ',' || arg[pos] == ';' || arg[pos] == ' ' || arg[pos] == '\t')) pos++;
        size_t s = pos;
        while (pos < len && arg[pos] != ',' && arg[pos] != ';' && arg[pos] != ' ' && arg[pos] != '\t') pos++;
        size_t wlen = pos - s;
        if (wlen < 3 || wlen > 127) continue;
        int ok = 1;
        for (size_t j = 0; j < wlen; j++) {
            uint8_t c = (uint8_t)arg[s + j];
            if (!is_ident(c) || (j == 0 && c >= '0' && c <= '9')) {
                ok = 0;
                break;
            }
        }
        if (!ok) continue;
        char tok[128];
        memcpy(tok, arg + s, wlen);
        tok[wlen] = '\0';
        int dup = 0;
        for (int k = 0; k < count; k++) {
            if (strcmp(syms[k], tok) == 0) {
                dup = 1;
                break;
            }
        }
        if (!dup) memcpy(syms[count++], tok, wlen + 1);
    }
    return count;
}

static void print_bucket(const char *label, const StrVec *v, size_t cap, size_t *used) {
    char buf[512];
    int n = snprintf(buf, sizeof(buf), "%s\n", label);
    if (*used + (size_t)n <= 4500) {
        fputs(buf, stdout);
        *used += (size_t)n;
    }
    if (v->count == 0) {
        if (*used + 9 <= 4500) {
            fputs("- (none)\n", stdout);
            *used += 9;
        }
        return;
    }
    size_t lim = v->count < cap ? v->count : cap;
    for (size_t i = 0; i < lim; i++) {
        size_t len = strlen(v->items[i]) + 3;
        if (*used + len > 4500) break;
        printf("- %s\n", v->items[i]);
        *used += len;
    }
}

static int cmd_impact(const char *root, const char *index_path, const char *symbols_arg) {
    char syms[QH_MAX_SYMS_QUERY][128];
    int sc = parse_symbols_arg(symbols_arg, syms);
    if (sc == 0) {
        fprintf(stderr, "qh-fast: no valid symbols\n");
        return 1;
    }
    IndexData idx;
    if (!ensure_and_load(root, index_path, &idx)) return 1;

    StrVec defs = {0}, tests = {0}, callers = {0};
    size_t total_hits = 0;
    for (uint32_t i = 0; i < idx.file_count && total_hits < QH_MAX_IMPACT_HITS; i++) {
        IndexEntry *e = &idx.entries[i];
        if (!is_source_ext(e->rel)) continue;
        int any_bloom = 0;
        for (int k = 0; k < sc; k++) {
            if (bloom_may_contain(e->bloom, (const uint8_t *)syms[k], strlen(syms[k]))) {
                any_bloom = 1;
                break;
            }
        }
        if (!any_bloom) continue;
        size_t flen = strlen(root) + strlen(e->rel) + 4;
        char *full = (char *)xmalloc(flen);
        snprintf(full, flen, "%s/%s", root, e->rel);
        size_t n = 0;
        uint8_t *buf = read_entire_file(full, &n);
        free(full);
        if (!buf) continue;
        char low_rel[1024];
        str_lower_copy(e->rel, low_rel, sizeof(low_rel));
        int file_is_test = (strstr(low_rel, "test") != NULL || strstr(low_rel, "spec") != NULL);
        size_t pos = 0;
        uint32_t lno = 1;
        while (pos < n && total_hits < QH_MAX_IMPACT_HITS) {
            size_t end = pos;
            while (end < n && buf[end] != '\n') end++;
            size_t lend = end;
            while (lend > pos && (buf[lend - 1] == '\r' || buf[lend - 1] == ' ' || buf[lend - 1] == '\t')) lend--;
            size_t lstart = pos;
            while (lstart < lend && (buf[lstart] == ' ' || buf[lstart] == '\t')) lstart++;
            size_t line_len = lend - lstart;
            const char *line = (const char *)buf + lstart;
            int hit = 0;
            for (int k = 0; k < sc; k++) {
                if (contains_word_bound(line, line_len, syms[k], strlen(syms[k]))) {
                    hit = 1;
                    break;
                }
            }
            if (hit) {
                char clipped[141];
                trim_utf8_cap(line, line_len, 140, clipped);
                char fmt[1280];
                snprintf(fmt, sizeof(fmt), "%s:%u: %s", e->rel, lno, clipped);
                char def_name[128] = {0};
                int is_def = 0;
                if (is_def_line(line, line_len, def_name, sizeof(def_name))) {
                    for (int k = 0; k < sc; k++) {
                        if (strcmp(def_name, syms[k]) == 0) {
                            is_def = 1;
                            break;
                        }
                    }
                }
                if (is_def) {
                    vec_push(&defs, fmt);
                } else if (file_is_test || strstr(clipped, "#[test]") || strstr(clipped, "def test_")) {
                    vec_push(&tests, fmt);
                } else {
                    vec_push(&callers, fmt);
                }
                total_hits++;
            }
            pos = (end < n) ? end + 1 : n;
            lno++;
        }
        free(buf);
    }
    char joined[1024] = {0};
    size_t jp = 0;
    for (int k = 0; k < sc; k++) {
        jp += (size_t)snprintf(joined + jp, sizeof(joined) - jp, "%s%s", k > 0 ? ", " : "", syms[k]);
    }
    char hdr[1200];
    int hn = snprintf(hdr, sizeof(hdr), "[Symbol Impact: %s (%zu hit(s))]\n", joined, total_hits);
    size_t used = (size_t)(hn > 0 ? hn : 0);
    fputs(hdr, stdout);
    print_bucket("[Definitions]", &defs, 12, &used);
    print_bucket("[Related Tests]", &tests, 15, &used);
    print_bucket("[Callers & References]", &callers, 25, &used);
    vec_free(&defs);
    vec_free(&tests);
    vec_free(&callers);
    free_index(&idx);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: qh-fast <version|index|query|candidates|symbols|impact> ...\n");
        return 2;
    }
    const char *cmd = argv[1];
    if (strcmp(cmd, "version") == 0) {
        printf("qh-fast %s\n", QH_VERSION);
        return 0;
    }
    if (strcmp(cmd, "index") == 0 && argc >= 4) {
        return build_index(argv[2], argv[3], 1);
    }
    if (strcmp(cmd, "query") == 0 && argc >= 5) {
        const char *glob = (argc >= 6) ? argv[5] : "*";
        int max_hits = (argc >= 7) ? atoi(argv[6]) : QH_MAX_HITS_DEFAULT;
        if (max_hits < 1) max_hits = QH_MAX_HITS_DEFAULT;
        int icase = 0;
        if (argc >= 8) {
            icase = (strcmp(argv[7], "1") == 0 || strcmp(argv[7], "true") == 0 ||
                     strcmp(argv[7], "icase") == 0);
        }
        return cmd_query(argv[2], argv[3], argv[4], glob, max_hits, icase);
    }
    if (strcmp(cmd, "candidates") == 0 && argc >= 5) {
        const char *glob = (argc >= 6) ? argv[5] : "*";
        return cmd_candidates(argv[2], argv[3], argv[4], glob);
    }
    if (strcmp(cmd, "symbols") == 0 && argc >= 4) {
        const char *query = (argc >= 5) ? argv[4] : "";
        int max_files = (argc >= 6) ? atoi(argv[5]) : 40;
        return cmd_symbols(argv[2], argv[3], query, max_files);
    }
    if (strcmp(cmd, "impact") == 0 && argc >= 5) {
        return cmd_impact(argv[2], argv[3], argv[4]);
    }
    fprintf(stderr, "qh-fast: invalid arguments for '%s'\n", cmd);
    return 2;
}
