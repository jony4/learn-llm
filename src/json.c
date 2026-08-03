#include "json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// Arena 分配器
// ============================================================================
// 思路：预先申请大块内存，之后每次"分配"只是把指针往前挪。
// 不支持单独释放 —— 但我们也不需要，整棵树同生共死。
// 好处：快（就是个加法）、不碎片、不会漏。

#define ARENA_BLOCK (256 * 1024)

typedef struct ArenaBlock {
    struct ArenaBlock *next;
    size_t             used, cap;
    char               data[];
} ArenaBlock;

typedef struct {
    ArenaBlock *head;
} Arena;

static void *arena_alloc(Arena *a, size_t n) {
    n = (n + 15) & ~(size_t)15;          // 16 字节对齐，避免未对齐访问
    if (!a->head || a->head->used + n > a->head->cap) {
        size_t cap = n > ARENA_BLOCK ? n : ARENA_BLOCK;
        ArenaBlock *b = malloc(sizeof(ArenaBlock) + cap);
        if (!b) return NULL;
        b->next = a->head;
        b->used = 0;
        b->cap  = cap;
        a->head = b;
    }
    void *p = a->head->data + a->head->used;
    a->head->used += n;
    return p;
}

static void arena_destroy(Arena *a) {
    ArenaBlock *b = a->head;
    while (b) {
        ArenaBlock *nx = b->next;
        free(b);
        b = nx;
    }
    a->head = NULL;
}

// ============================================================================
// 解析器状态
// ============================================================================

typedef struct {
    const char *s, *end;
    Arena      *arena;
    JsonDoc    *doc;
} P;

static int fail(P *p, const char *msg) {
    snprintf(p->doc->error, sizeof(p->doc->error), "%s", msg);
    p->doc->error_pos = (size_t)(p->s - (p->end - (p->end - p->s)));
    return 0;
}

static void skip_ws(P *p) {
    while (p->s < p->end) {
        char c = *p->s;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') p->s++;
        else break;
    }
}

static int parse_value(P *p, JsonValue *out);

// --- 字符串 ---------------------------------------------------------------
// JSON 字符串里可能有 \n \" \uXXXX 这类转义，必须还原成真实字节。
// vocab.json 里大量出现（比如 "ä½ " 这种字节级 BPE 的编码）。

// 把一个 Unicode 码点按 UTF-8 写入 dst，返回写了几字节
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

static int hex4(const char *s, unsigned *out) {
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        char c = s[i];
        v <<= 4;
        if (c >= '0' && c <= '9')      v |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
        else return 0;
    }
    *out = v;
    return 1;
}

// 解析字符串，结果写入 arena（NUL 结尾），长度写入 *len_out
static int parse_string(P *p, const char **out, size_t *len_out) {
    if (p->s >= p->end || *p->s != '"') return fail(p, "期望字符串起始的双引号");
    p->s++;

    // 先扫一遍确定上界：转义后长度只会变短或相等（\uXXXX 6 字节 → 最多 4 字节 UTF-8）
    const char *scan = p->s;
    while (scan < p->end && *scan != '"') {
        if (*scan == '\\') scan++;
        scan++;
    }
    if (scan >= p->end) return fail(p, "字符串没有闭合");
    size_t raw_len = (size_t)(scan - p->s);

    char *buf = arena_alloc(p->arena, raw_len + 1);
    if (!buf) return fail(p, "内存不足");
    size_t n = 0;

    while (p->s < p->end && *p->s != '"') {
        if (*p->s != '\\') { buf[n++] = *p->s++; continue; }
        p->s++;                                     // 吃掉反斜杠
        if (p->s >= p->end) return fail(p, "转义序列被截断");
        char c = *p->s++;
        switch (c) {
            case '"':  buf[n++] = '"';  break;
            case '\\': buf[n++] = '\\'; break;
            case '/':  buf[n++] = '/';  break;
            case 'b':  buf[n++] = '\b'; break;
            case 'f':  buf[n++] = '\f'; break;
            case 'n':  buf[n++] = '\n'; break;
            case 'r':  buf[n++] = '\r'; break;
            case 't':  buf[n++] = '\t'; break;
            case 'u': {
                unsigned cp;
                if (p->s + 4 > p->end || !hex4(p->s, &cp)) return fail(p, "\\u 后面不是 4 位十六进制");
                p->s += 4;
                // UTF-16 代理对：高位 D800-DBFF 后面必须跟低位 DC00-DFFF
                if (cp >= 0xD800 && cp <= 0xDBFF && p->s + 6 <= p->end &&
                    p->s[0] == '\\' && p->s[1] == 'u') {
                    unsigned lo;
                    if (hex4(p->s + 2, &lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        p->s += 6;
                    }
                }
                n += (size_t)utf8_encode(cp, buf + n);
                break;
            }
            default: return fail(p, "未知的转义字符");
        }
    }
    if (p->s >= p->end) return fail(p, "字符串没有闭合");
    p->s++;                                          // 吃掉结尾的引号
    buf[n] = '\0';
    *out = buf;
    if (len_out) *len_out = n;
    return 1;
}

// --- 数组 / 对象 -----------------------------------------------------------
// 元素个数事先不知道，先用可增长的临时数组收着，最后整体拷进 arena。

static int parse_array(P *p, JsonValue *out) {
    p->s++;                                          // 吃掉 '['
    JsonValue *tmp = NULL;
    size_t cnt = 0, cap = 0;

    skip_ws(p);
    if (p->s < p->end && *p->s == ']') {
        p->s++;
        out->type = JSON_ARRAY;
        out->u.array.items = NULL;
        out->u.array.count = 0;
        return 1;
    }
    for (;;) {
        if (cnt == cap) {
            cap = cap ? cap * 2 : 8;
            JsonValue *nt = realloc(tmp, cap * sizeof(JsonValue));
            if (!nt) { free(tmp); return fail(p, "内存不足"); }
            tmp = nt;
        }
        skip_ws(p);
        if (!parse_value(p, &tmp[cnt])) { free(tmp); return 0; }
        cnt++;
        skip_ws(p);
        if (p->s >= p->end) { free(tmp); return fail(p, "数组没有闭合"); }
        if (*p->s == ',') { p->s++; continue; }
        if (*p->s == ']') { p->s++; break; }
        free(tmp);
        return fail(p, "数组里期望 ',' 或 ']'");
    }
    JsonValue *items = arena_alloc(p->arena, cnt * sizeof(JsonValue));
    if (!items) { free(tmp); return fail(p, "内存不足"); }
    memcpy(items, tmp, cnt * sizeof(JsonValue));
    free(tmp);
    out->type = JSON_ARRAY;
    out->u.array.items = items;
    out->u.array.count = cnt;
    return 1;
}

static int parse_object(P *p, JsonValue *out) {
    p->s++;                                          // 吃掉 '{'
    JsonMember *tmp = NULL;
    size_t cnt = 0, cap = 0;

    skip_ws(p);
    if (p->s < p->end && *p->s == '}') {
        p->s++;
        out->type = JSON_OBJECT;
        out->u.object.members = NULL;
        out->u.object.count = 0;
        return 1;
    }
    for (;;) {
        if (cnt == cap) {
            cap = cap ? cap * 2 : 8;
            JsonMember *nt = realloc(tmp, cap * sizeof(JsonMember));
            if (!nt) { free(tmp); return fail(p, "内存不足"); }
            tmp = nt;
        }
        skip_ws(p);
        if (!parse_string(p, &tmp[cnt].key, NULL)) { free(tmp); return 0; }
        skip_ws(p);
        if (p->s >= p->end || *p->s != ':') { free(tmp); return fail(p, "键后面缺少 ':'"); }
        p->s++;
        skip_ws(p);
        JsonValue *v = arena_alloc(p->arena, sizeof(JsonValue));
        if (!v) { free(tmp); return fail(p, "内存不足"); }
        if (!parse_value(p, v)) { free(tmp); return 0; }
        tmp[cnt].value = v;
        cnt++;
        skip_ws(p);
        if (p->s >= p->end) { free(tmp); return fail(p, "对象没有闭合"); }
        if (*p->s == ',') { p->s++; continue; }
        if (*p->s == '}') { p->s++; break; }
        free(tmp);
        return fail(p, "对象里期望 ',' 或 '}'");
    }
    JsonMember *ms = arena_alloc(p->arena, cnt * sizeof(JsonMember));
    if (!ms) { free(tmp); return fail(p, "内存不足"); }
    memcpy(ms, tmp, cnt * sizeof(JsonMember));
    free(tmp);
    out->type = JSON_OBJECT;
    out->u.object.members = ms;
    out->u.object.count = cnt;
    return 1;
}

static int parse_value(P *p, JsonValue *out) {
    skip_ws(p);
    if (p->s >= p->end) return fail(p, "内容意外结束");
    char c = *p->s;
    switch (c) {
        case '{': return parse_object(p, out);
        case '[': return parse_array(p, out);
        case '"': {
            out->type = JSON_STRING;
            return parse_string(p, &out->u.string.ptr, &out->u.string.len);
        }
        case 't':
            if (p->end - p->s < 4 || memcmp(p->s, "true", 4)) return fail(p, "非法字面量");
            p->s += 4; out->type = JSON_BOOL; out->u.boolean = 1; return 1;
        case 'f':
            if (p->end - p->s < 5 || memcmp(p->s, "false", 5)) return fail(p, "非法字面量");
            p->s += 5; out->type = JSON_BOOL; out->u.boolean = 0; return 1;
        case 'n':
            if (p->end - p->s < 4 || memcmp(p->s, "null", 4)) return fail(p, "非法字面量");
            p->s += 4; out->type = JSON_NULL; return 1;
        default: {
            // 数字。strtod 需要 NUL 结尾的缓冲，这里先拷到栈上的小数组。
            char buf[64];
            size_t n = 0;
            while (p->s < p->end && n < sizeof(buf) - 1) {
                char ch = *p->s;
                if ((ch >= '0' && ch <= '9') || ch == '-' || ch == '+' ||
                    ch == '.' || ch == 'e' || ch == 'E') { buf[n++] = ch; p->s++; }
                else break;
            }
            if (n == 0) return fail(p, "无法识别的值");
            buf[n] = '\0';
            char *endp = NULL;
            double d = strtod(buf, &endp);
            if (endp == buf) return fail(p, "数字格式错误");
            out->type = JSON_NUMBER;
            out->u.number = d;
            return 1;
        }
    }
}

// ============================================================================
// 对外接口
// ============================================================================

int json_parse(JsonDoc *doc, const char *text, size_t len) {
    memset(doc, 0, sizeof(*doc));
    Arena *a = calloc(1, sizeof(Arena));
    if (!a) { snprintf(doc->error, sizeof(doc->error), "内存不足"); return 0; }
    doc->arena = a;

    P p = { .s = text, .end = text + len, .arena = a, .doc = doc };
    JsonValue *root = arena_alloc(a, sizeof(JsonValue));
    if (!root) { json_free(doc); snprintf(doc->error, sizeof(doc->error), "内存不足"); return 0; }
    if (!parse_value(&p, root)) { json_free(doc); return 0; }
    doc->root = root;
    return 1;
}

void json_free(JsonDoc *doc) {
    if (doc->arena) {
        arena_destroy((Arena *)doc->arena);
        free(doc->arena);
        doc->arena = NULL;
    }
    doc->root = NULL;
}

// 线性查找。对象成员通常几十个，够用；
// vocab.json 那 15 万条不会用这个接口，而是自己建哈希表。
const JsonValue *json_get(const JsonValue *obj, const char *key) {
    if (!obj || obj->type != JSON_OBJECT) return NULL;
    for (size_t i = 0; i < obj->u.object.count; i++)
        if (strcmp(obj->u.object.members[i].key, key) == 0)
            return obj->u.object.members[i].value;
    return NULL;
}

const char *json_get_str(const JsonValue *obj, const char *key, const char *def) {
    const JsonValue *v = json_get(obj, key);
    return (v && v->type == JSON_STRING) ? v->u.string.ptr : def;
}

double json_get_num(const JsonValue *obj, const char *key, double def) {
    const JsonValue *v = json_get(obj, key);
    return (v && v->type == JSON_NUMBER) ? v->u.number : def;
}

int json_get_int(const JsonValue *obj, const char *key, int def) {
    const JsonValue *v = json_get(obj, key);
    return (v && v->type == JSON_NUMBER) ? (int)v->u.number : def;
}

int json_get_bool(const JsonValue *obj, const char *key, int def) {
    const JsonValue *v = json_get(obj, key);
    if (!v) return def;
    if (v->type == JSON_BOOL)   return v->u.boolean;
    if (v->type == JSON_NUMBER) return v->u.number != 0;
    return def;
}

const JsonValue *json_at(const JsonValue *arr, size_t i) {
    if (!arr || arr->type != JSON_ARRAY || i >= arr->u.array.count) return NULL;
    return &arr->u.array.items[i];
}
