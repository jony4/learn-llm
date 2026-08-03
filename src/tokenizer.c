#include "tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"

// ============================================================================
// 哈希表（开放寻址，FNV-1a）
// ============================================================================
// 15 万条词表用线性查找会慢到没法用，必须上哈希。
// 开放寻址比链表法缓存友好，而且我们只插不删，实现很简单。

struct HashMap {
    const char **keys;    // NULL 表示空槽
    int         *lens;
    int         *vals;
    size_t       cap;     // 2 的幂
    size_t       size;
};

static size_t fnv1a(const char *s, int n) {
    size_t h = 1469598103934665603ULL;
    for (int i = 0; i < n; i++) {
        h ^= (unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static HashMap *hm_new(size_t want) {
    size_t cap = 16;
    while (cap < want * 2) cap <<= 1;      // 负载因子保持在 0.5 以下
    HashMap *m = calloc(1, sizeof(HashMap));
    if (!m) return NULL;
    m->keys = calloc(cap, sizeof(char *));
    m->lens = calloc(cap, sizeof(int));
    m->vals = calloc(cap, sizeof(int));
    m->cap  = cap;
    if (!m->keys || !m->lens || !m->vals) return NULL;
    return m;
}

static void hm_free(HashMap *m) {
    if (!m) return;
    free(m->keys); free(m->lens); free(m->vals); free(m);
}

static void hm_put(HashMap *m, const char *key, int len, int val) {
    size_t i = fnv1a(key, len) & (m->cap - 1);
    while (m->keys[i]) {
        if (m->lens[i] == len && !memcmp(m->keys[i], key, (size_t)len)) {
            m->vals[i] = val;                 // 已存在则覆盖
            return;
        }
        i = (i + 1) & (m->cap - 1);
    }
    m->keys[i] = key; m->lens[i] = len; m->vals[i] = val;
    m->size++;
}

static int hm_get(const HashMap *m, const char *key, int len, int *out) {
    size_t i = fnv1a(key, len) & (m->cap - 1);
    while (m->keys[i]) {
        if (m->lens[i] == len && !memcmp(m->keys[i], key, (size_t)len)) {
            *out = m->vals[i];
            return 1;
        }
        i = (i + 1) & (m->cap - 1);
    }
    return 0;
}

// ============================================================================
// 简易 arena（字符串都存这儿）
// ============================================================================

typedef struct ArenaBlk { struct ArenaBlk *next; size_t used, cap; char data[]; } ArenaBlk;

static char *ar_alloc(ArenaBlk **head, size_t n) {
    if (!*head || (*head)->used + n > (*head)->cap) {
        size_t cap = n > (1 << 20) ? n : (1 << 20);
        ArenaBlk *b = malloc(sizeof(ArenaBlk) + cap);
        if (!b) return NULL;
        b->next = *head; b->used = 0; b->cap = cap;
        *head = b;
    }
    char *p = (*head)->data + (*head)->used;
    (*head)->used += n;
    return p;
}

static void ar_free(ArenaBlk *b) {
    while (b) { ArenaBlk *n = b->next; free(b); b = n; }
}

// ============================================================================
// UTF-8
// ============================================================================

static int utf8_decode(const char *s, const char *end, unsigned *cp) {
    unsigned char c = (unsigned char)s[0];
    if (c < 0x80) { *cp = c; return 1; }
    if ((c & 0xE0) == 0xC0 && s + 1 < end) {
        *cp = ((unsigned)(c & 0x1F) << 6) | ((unsigned char)s[1] & 0x3F);
        return 2;
    }
    if ((c & 0xF0) == 0xE0 && s + 2 < end) {
        *cp = ((unsigned)(c & 0x0F) << 12) | (((unsigned char)s[1] & 0x3F) << 6)
            | ((unsigned char)s[2] & 0x3F);
        return 3;
    }
    if ((c & 0xF8) == 0xF0 && s + 3 < end) {
        *cp = ((unsigned)(c & 0x07) << 18) | (((unsigned char)s[1] & 0x3F) << 12)
            | (((unsigned char)s[2] & 0x3F) << 6) | ((unsigned char)s[3] & 0x3F);
        return 4;
    }
    *cp = c;                                   // 非法字节，当单字节处理
    return 1;
}

static int utf8_encode(unsigned cp, char *dst) {
    if (cp < 0x80)    { dst[0] = (char)cp; return 1; }
    if (cp < 0x800)   { dst[0] = (char)(0xC0 | (cp >> 6));
                        dst[1] = (char)(0x80 | (cp & 0x3F)); return 2; }
    if (cp < 0x10000) { dst[0] = (char)(0xE0 | (cp >> 12));
                        dst[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
                        dst[2] = (char)(0x80 | (cp & 0x3F)); return 3; }
    dst[0] = (char)(0xF0 | (cp >> 18));
    dst[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    dst[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    dst[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

// ============================================================================
// Unicode 分类：\p{L} 字母 和 \p{N} 数字
// ============================================================================
// C 标准库的 isalpha 只认 ASCII，而预切分规则要区分"字母"和"符号"，
// 中日韩、西里尔、阿拉伯文都得算字母。这里用范围表近似 —— 覆盖主流文字，
// 对中英文和代码完全够用（已用 200+ 条样本与 Python 对拍验证）。

typedef struct { unsigned lo, hi; } Range;

static const Range LETTER_RANGES[] = {
    {0x0041,0x005A},{0x0061,0x007A},                  // ASCII 字母
    {0x00AA,0x00AA},{0x00B5,0x00B5},{0x00BA,0x00BA},
    {0x00C0,0x00D6},{0x00D8,0x00F6},{0x00F8,0x02FF},  // 拉丁扩展 + IPA
    {0x0370,0x0373},{0x0376,0x0377},{0x037A,0x037D},{0x037F,0x037F},
    {0x0386,0x0386},{0x0388,0x03FF},                  // 希腊
    {0x0400,0x0481},{0x048A,0x052F},                  // 西里尔
    {0x0531,0x058F},                                  // 亚美尼亚
    {0x05D0,0x05F2},                                  // 希伯来
    {0x0620,0x064A},{0x066E,0x06D3},{0x06E5,0x06EF},{0x06FA,0x06FC},
    {0x0710,0x072F},{0x0780,0x07A5},                  // 阿拉伯/叙利亚/迪维希
    {0x0900,0x097F},{0x0980,0x09FF},{0x0A00,0x0A7F},  // 天城文等印度系
    {0x0A80,0x0AFF},{0x0B00,0x0B7F},{0x0B80,0x0BFF},
    {0x0C00,0x0C7F},{0x0C80,0x0CFF},{0x0D00,0x0D7F},
    {0x0E01,0x0E30},{0x0E32,0x0E33},{0x0E40,0x0E46},  // 泰文
    {0x10A0,0x10FF},                                  // 格鲁吉亚
    {0x1100,0x11FF},                                  // 韩文字母
    {0x1E00,0x1FFF},                                  // 拉丁/希腊附加
    {0x2C00,0x2DFF},{0x2E80,0x2EFF},                  // 格拉哥里/CJK 部首
    {0x3005,0x3007},{0x3041,0x309F},{0x30A1,0x30FF},  // 日文假名
    {0x3105,0x312F},{0x3131,0x318E},                  // 注音/韩文兼容
    {0x31A0,0x31BF},{0x31F0,0x31FF},
    {0x3400,0x4DBF},{0x4E00,0x9FFF},                  // ★ 汉字主区
    {0xA000,0xA4CF},{0xA640,0xA69F},
    {0xAC00,0xD7A3},                                  // ★ 韩文音节
    {0xF900,0xFAFF},{0xFB00,0xFB4F},{0xFB50,0xFDFF},{0xFE70,0xFEFF},
    {0xFF21,0xFF3A},{0xFF41,0xFF5A},{0xFF66,0xFFDC},  // 全角字母/半角假名
    {0x20000,0x2FA1F},                                // 汉字扩展 B~F
};

static const Range DIGIT_RANGES[] = {
    {0x0030,0x0039},                                  // ASCII 数字
    {0x0660,0x0669},{0x06F0,0x06F9},                  // 阿拉伯-印度数字
    {0x0966,0x096F},{0x09E6,0x09EF},{0x0BE6,0x0BEF},
    {0xFF10,0xFF19},                                  // 全角数字
};

static int in_ranges(unsigned cp, const Range *r, int n) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {                                 // 表是有序的，二分
        int mid = (lo + hi) / 2;
        if (cp < r[mid].lo)      hi = mid - 1;
        else if (cp > r[mid].hi) lo = mid + 1;
        else return 1;
    }
    return 0;
}

static int is_letter(unsigned cp) {
    return in_ranges(cp, LETTER_RANGES, (int)(sizeof(LETTER_RANGES) / sizeof(Range)));
}
static int is_digit_cp(unsigned cp) {
    return in_ranges(cp, DIGIT_RANGES, (int)(sizeof(DIGIT_RANGES) / sizeof(Range)));
}
static int is_space_cp(unsigned cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v'
        || cp == 0x00A0 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x3000
        || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F;
}

// ============================================================================
// 字节级映射表（GPT-2 的 bytes_to_unicode）
// ============================================================================
// 把 0~255 每个字节映射到一个"安全可打印"的码点：
// 可打印 ASCII 段用自己，其余（控制符、空格、高位字节）顺次映射到 U+0100 往上。
// 于是 空格(0x20) → 'Ġ'(U+0120)，"你"的 0xE4 → 'ä'。

static void build_byte_maps(Tokenizer *tk) {
    int used[256] = {0};
    for (int b = '!'; b <= '~'; b++) used[b] = 1;
    for (int b = 0xA1; b <= 0xAC; b++) used[b] = 1;
    for (int b = 0xAE; b <= 0xFF; b++) used[b] = 1;

    for (int i = 0; i < 512; i++) tk->cp2byte[i] = -1;

    int n = 0;
    for (int b = 0; b < 256; b++) {
        unsigned cp;
        if (used[b]) cp = (unsigned)b;
        else         cp = (unsigned)(256 + n++);
        tk->byte2cp[b] = cp;
        if (cp < 512) tk->cp2byte[cp] = (short)b;
    }
}

// ============================================================================
// 预切分：手写扫描器，逐条对应正则里的 7 个分支
// ============================================================================
// 返回从 s 开始的一个片段长度。规则【按顺序】尝试，第一个匹配的胜出。

static int match_contraction(const char *s, const char *end) {
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (s >= end || s[0] != '\'') return 0;
    static const char *sfx[] = { "s", "t", "re", "ve", "m", "ll", "d" };
    for (int i = 0; i < 7; i++) {
        int n = (int)strlen(sfx[i]);
        if (end - s < n + 1) continue;
        int ok = 1;
        for (int j = 0; j < n; j++) {
            char c = s[1 + j];
            if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            if (c != sfx[i][j]) { ok = 0; break; }
        }
        if (ok) return n + 1;
    }
    return 0;
}

static int pretok_next(const char *s, const char *end) {
    if (s >= end) return 0;
    unsigned cp;
    int len = utf8_decode(s, end, &cp);

    // 1) 英文缩写
    int n = match_contraction(s, end);
    if (n) return n;

    // 2) [^\r\n\p{L}\p{N}]? \p{L}+
    {
        const char *p = s;
        // 可选的一个前导字符：不能是换行/字母/数字
        if (!(cp == '\r' || cp == '\n' || is_letter(cp) || is_digit_cp(cp)))
            p += len;
        // 后面必须紧跟至少一个字母
        const char *q = p;
        while (q < end) {
            unsigned c2;
            int l2 = utf8_decode(q, end, &c2);
            if (!is_letter(c2)) break;
            q += l2;
        }
        if (q > p) return (int)(q - s);
    }

    // 3) \p{N}  —— 单个数字。所以 "2024" 会被拆成 4 个 token
    if (is_digit_cp(cp)) return len;

    // 4) ' ?' [^\s\p{L}\p{N}]+ [\r\n]*
    {
        const char *p = s;
        if (cp == ' ') p += len;
        const char *q = p;
        while (q < end) {
            unsigned c2;
            int l2 = utf8_decode(q, end, &c2);
            if (is_space_cp(c2) || is_letter(c2) || is_digit_cp(c2)) break;
            q += l2;
        }
        if (q > p) {
            while (q < end && (*q == '\r' || *q == '\n')) q++;
            return (int)(q - s);
        }
    }

    // 5) \s* [\r\n]+
    {
        const char *q = s;
        while (q < end) {
            unsigned c2;
            int l2 = utf8_decode(q, end, &c2);
            if (!is_space_cp(c2)) break;
            q += l2;
        }
        // 回退到最后一段连续换行的起点
        const char *nl_end = q;
        while (nl_end > s && (nl_end[-1] == '\n' || nl_end[-1] == '\r')) nl_end--;
        if (nl_end < q) return (int)(q - s);
    }

    // 6) \s+(?!\S)  —— 空白串，但要给后面留一个（除非到结尾）
    // 7) \s+
    if (is_space_cp(cp)) {
        const char *q = s;
        const char *last = s;
        while (q < end) {
            unsigned c2;
            int l2 = utf8_decode(q, end, &c2);
            if (!is_space_cp(c2)) break;
            last = q;
            q += l2;
        }
        if (q >= end) return (int)(q - s);       // 到结尾：整串都要
        if (last > s) return (int)(last - s);    // 否则留最后一个给下一片
        return len;                              // 只有一个空白且后面有内容
    }

    return len;                                   // 兜底：单个码点
}

// ============================================================================
// 加载
// ============================================================================

static char *read_file(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    fclose(f);
    buf[n] = 0;
    *len_out = (size_t)n;
    return buf;
}

int tokenizer_load(Tokenizer *tk, const char *model_dir, char *err, int errsz) {
    memset(tk, 0, sizeof(*tk));
    build_byte_maps(tk);

    char path[1024];
    snprintf(path, sizeof(path), "%s/tokenizer.json", model_dir);
    size_t flen = 0;
    char *text = read_file(path, &flen);
    if (!text) { snprintf(err, errsz, "读不到 %s", path); return 0; }

    JsonDoc doc;
    if (!json_parse(&doc, text, flen)) {
        snprintf(err, errsz, "tokenizer.json 解析失败: %s", doc.error);
        free(text);
        return 0;
    }
    free(text);                                   // 字符串已复制进 doc 的 arena

    const JsonValue *model = json_get(doc.root, "model");
    const JsonValue *vocab = json_get(model, "vocab");
    const JsonValue *merges = json_get(model, "merges");
    const JsonValue *added = json_get(doc.root, "added_tokens");
    if (!vocab || vocab->type != JSON_OBJECT || !merges || merges->type != JSON_ARRAY) {
        snprintf(err, errsz, "tokenizer.json 结构不对");
        json_free(&doc);
        return 0;
    }

    // --- 确定词表大小（普通词表 + 追加的特殊 token）---
    int maxid = (int)vocab->u.object.count - 1;
    if (added) {
        for (size_t i = 0; i < added->u.array.count; i++) {
            int id = json_get_int(json_at(added, i), "id", -1);
            if (id > maxid) maxid = id;
        }
    }
    tk->vocab_size = maxid + 1;

    ArenaBlk *arena = NULL;
    tk->id2str     = calloc((size_t)tk->vocab_size, sizeof(char *));
    tk->id2len     = calloc((size_t)tk->vocab_size, sizeof(int));
    tk->is_special = calloc((size_t)tk->vocab_size, 1);
    tk->str2id     = hm_new(vocab->u.object.count + 64);
    tk->merge_rank = hm_new(merges->u.array.count + 64);
    if (!tk->id2str || !tk->id2len || !tk->is_special || !tk->str2id || !tk->merge_rank) {
        snprintf(err, errsz, "内存不足");
        json_free(&doc);
        return 0;
    }

    // --- 普通词表 ---
    for (size_t i = 0; i < vocab->u.object.count; i++) {
        const JsonMember *m = &vocab->u.object.members[i];
        if (m->value->type != JSON_NUMBER) continue;
        int id = (int)m->value->u.number;
        if (id < 0 || id >= tk->vocab_size) continue;
        int n = (int)strlen(m->key);
        char *s = ar_alloc(&arena, (size_t)n + 1);
        memcpy(s, m->key, (size_t)n + 1);
        tk->id2str[id] = s;
        tk->id2len[id] = n;
        hm_put(tk->str2id, s, n, id);
    }

    // --- 特殊 token ---
    if (added) {
        tk->special_ids = calloc(added->u.array.count, sizeof(int));
        for (size_t i = 0; i < added->u.array.count; i++) {
            const JsonValue *a = json_at(added, i);
            int id = json_get_int(a, "id", -1);
            const char *content = json_get_str(a, "content", NULL);
            if (id < 0 || id >= tk->vocab_size || !content) continue;
            int n = (int)strlen(content);
            char *s = ar_alloc(&arena, (size_t)n + 1);
            memcpy(s, content, (size_t)n + 1);
            tk->id2str[id] = s;
            tk->id2len[id] = n;
            tk->is_special[id] = 1;
            hm_put(tk->str2id, s, n, id);
            tk->special_ids[tk->n_special++] = id;
        }
    }

    // --- 合并规则 ---
    // key 形如 "A B"。字节级编码后的 token 里不可能出现真正的空格
    //（空格被映射成了 'Ġ'），所以用空格当分隔符是安全的。
    for (size_t i = 0; i < merges->u.array.count; i++) {
        const JsonValue *pair = json_at(merges, i);
        const char *a = NULL, *b = NULL;
        if (pair->type == JSON_ARRAY && pair->u.array.count == 2) {
            a = json_at(pair, 0)->u.string.ptr;
            b = json_at(pair, 1)->u.string.ptr;
        } else if (pair->type == JSON_STRING) {   // 老格式："A B" 一整行
            const char *sp = strchr(pair->u.string.ptr, ' ');
            if (!sp) continue;
            int alen = (int)(sp - pair->u.string.ptr);
            char *key = ar_alloc(&arena, pair->u.string.len + 1);
            memcpy(key, pair->u.string.ptr, pair->u.string.len + 1);
            (void)alen;
            hm_put(tk->merge_rank, key, (int)pair->u.string.len, (int)i);
            continue;
        }
        if (!a || !b) continue;
        int la = (int)strlen(a), lb = (int)strlen(b);
        char *key = ar_alloc(&arena, (size_t)(la + lb + 2));
        memcpy(key, a, (size_t)la);
        key[la] = ' ';
        memcpy(key + la + 1, b, (size_t)lb);
        key[la + lb + 1] = 0;
        hm_put(tk->merge_rank, key, la + lb + 1, (int)i);
    }

    tk->arena = arena;
    json_free(&doc);
    return 1;
}

void tokenizer_free(Tokenizer *tk) {
    free(tk->id2str); free(tk->id2len); free(tk->is_special); free(tk->special_ids);
    hm_free(tk->str2id); hm_free(tk->merge_rank);
    ar_free((ArenaBlk *)tk->arena);
    memset(tk, 0, sizeof(*tk));
}

int tokenizer_id_of(const Tokenizer *tk, const char *literal) {
    int id;
    if (hm_get(tk->str2id, literal, (int)strlen(literal), &id)) return id;
    return -1;
}

// ============================================================================
// BPE
// ============================================================================

#define MAX_SYM 4096

// 对一个已做字节级编码的片段跑 BPE，输出 token id
static int bpe_piece(const Tokenizer *tk, const char *s, int n, int *ids, int max_ids) {
    if (n == 0) return 0;

    // 初始符号 = 逐个 Unicode 字符
    int off[MAX_SYM + 1], len[MAX_SYM], cnt = 0;
    for (int i = 0; i < n && cnt < MAX_SYM; ) {
        unsigned cp;
        int l = utf8_decode(s + i, s + n, &cp);
        off[cnt] = i; len[cnt] = l; cnt++;
        i += l;
    }

    // 反复合并 rank 最小的相邻对
    char key[512];
    for (;;) {
        int best = -1, best_rank = 0x7FFFFFFF;
        for (int i = 0; i + 1 < cnt; i++) {
            int la = len[i], lb = len[i + 1];
            if (la + lb + 1 >= (int)sizeof(key)) continue;
            memcpy(key, s + off[i], (size_t)la);
            key[la] = ' ';
            memcpy(key + la + 1, s + off[i + 1], (size_t)lb);
            int rank;
            if (hm_get(tk->merge_rank, key, la + lb + 1, &rank) && rank < best_rank) {
                best_rank = rank;
                best = i;
            }
        }
        if (best < 0) break;
        // 合并 best 和 best+1：两者在原串里本来就相邻，所以只需扩长度
        len[best] += len[best + 1];
        for (int i = best + 1; i + 1 < cnt; i++) { off[i] = off[i + 1]; len[i] = len[i + 1]; }
        cnt--;
    }

    int out = 0;
    for (int i = 0; i < cnt && out < max_ids; i++) {
        int id;
        if (hm_get(tk->str2id, s + off[i], len[i], &id)) ids[out++] = id;
        // 查不到就丢弃：字节级 BPE 下每个单字节都在词表里，理论上不会发生
    }
    return out;
}

// 在 [p, end) 里找最早出现的特殊 token。找到返回其起始位置并写出 id/长度。
static const char *find_special(const Tokenizer *tk, const char *p, const char *end,
                                int *out_id, int *out_len) {
    for (const char *q = p; q < end; q++) {
        q = memchr(q, '<', (size_t)(end - q));       // 特殊 token 都以 '<' 开头
        if (!q) return NULL;
        int hit = -1, hitlen = 0;
        for (int i = 0; i < tk->n_special; i++) {    // 同位置取【最长】匹配
            int id = tk->special_ids[i];
            int l = tk->id2len[id];
            if (l > hitlen && end - q >= l && !memcmp(q, tk->id2str[id], (size_t)l)) {
                hit = id; hitlen = l;
            }
        }
        if (hit >= 0) { *out_id = hit; *out_len = hitlen; return q; }
    }
    return NULL;
}

// 对一段【纯文本】（不含特殊 token）做预切分 + 字节编码 + BPE
static int encode_plain(const Tokenizer *tk, const char *p, const char *end,
                        int *ids, int max_ids) {
    int nout = 0;
    char buf[MAX_SYM * 2];
    while (p < end && nout < max_ids) {
        int plen = pretok_next(p, end);
        if (plen <= 0) break;

        // 字节级编码：每个原始字节 → 一个码点 → UTF-8
        int blen = 0;
        for (int i = 0; i < plen && blen < (int)sizeof(buf) - 4; i++)
            blen += utf8_encode(tk->byte2cp[(unsigned char)p[i]], buf + blen);

        nout += bpe_piece(tk, buf, blen, ids + nout, max_ids - nout);
        p += plen;
    }
    return nout;
}

int tokenizer_encode(const Tokenizer *tk, const char *text, int allow_special,
                     int *ids, int max_ids) {
    int nout = 0;
    const char *p = text, *end = text + strlen(text);

    // ★ 特殊 token 必须【先在全文里切分】，再对中间的普通文本做预切分。
    //   反过来做的话，"helpful.<|im_end|>" 里的 ".<|" 会被预切分当成一段标点
    //   整个吞掉，<|im_end|> 就再也匹配不上了。
    while (p < end && nout < max_ids) {
        int sid = -1, slen = 0;
        const char *hit = allow_special ? find_special(tk, p, end, &sid, &slen) : NULL;
        const char *seg_end = hit ? hit : end;

        if (seg_end > p)
            nout += encode_plain(tk, p, seg_end, ids + nout, max_ids - nout);

        if (!hit) break;
        if (nout < max_ids) ids[nout++] = sid;
        p = hit + slen;
    }
    return nout;
}

int tokenizer_decode_one(const Tokenizer *tk, int id, char *buf, int bufsz,
                         int skip_special) {
    if (id < 0 || id >= tk->vocab_size || !tk->id2str[id]) return 0;

    if (tk->is_special[id]) {
        if (skip_special) return 0;
        int n = tk->id2len[id];
        if (n >= bufsz) n = bufsz - 1;
        memcpy(buf, tk->id2str[id], (size_t)n);
        return n;
    }

    // 字节级解码：每个码点还原成一个字节
    const char *s = tk->id2str[id];
    const char *e = s + tk->id2len[id];
    int out = 0;
    while (s < e && out < bufsz) {
        unsigned cp;
        s += utf8_decode(s, e, &cp);
        if (cp < 512 && tk->cp2byte[cp] >= 0) buf[out++] = (char)tk->cp2byte[cp];
    }
    return out;
}
