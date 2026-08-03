#include "safetensors.h"

#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "json.h"

const char *st_dtype_name(StDtype d) {
    switch (d) {
        case ST_BF16: return "BF16";
        case ST_F16:  return "F16";
        case ST_F32:  return "F32";
        case ST_F64:  return "F64";
        case ST_I8:   return "I8";
        case ST_U8:   return "U8";
        case ST_I16:  return "I16";
        case ST_I32:  return "I32";
        case ST_I64:  return "I64";
        case ST_BOOL: return "BOOL";
        default:      return "UNKNOWN";
    }
}

size_t st_dtype_size(StDtype d) {
    switch (d) {
        case ST_F64: case ST_I64:            return 8;
        case ST_F32: case ST_I32:            return 4;
        case ST_BF16: case ST_F16: case ST_I16: return 2;
        case ST_I8: case ST_U8: case ST_BOOL:   return 1;
        default: return 0;
    }
}

static StDtype parse_dtype(const char *s) {
    if (!s) return ST_DTYPE_UNKNOWN;
    if (!strcmp(s, "BF16")) return ST_BF16;
    if (!strcmp(s, "F16"))  return ST_F16;
    if (!strcmp(s, "F32"))  return ST_F32;
    if (!strcmp(s, "F64"))  return ST_F64;
    if (!strcmp(s, "I8"))   return ST_I8;
    if (!strcmp(s, "U8"))   return ST_U8;
    if (!strcmp(s, "I16"))  return ST_I16;
    if (!strcmp(s, "I32"))  return ST_I32;
    if (!strcmp(s, "I64"))  return ST_I64;
    if (!strcmp(s, "BOOL")) return ST_BOOL;
    return ST_DTYPE_UNKNOWN;
}

int64_t st_numel(const StTensor *t) {
    int64_t n = 1;
    for (int i = 0; i < t->ndim; i++) n *= t->shape[i];
    return n;
}

static int st_fail(SafeTensors *st, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(st->error, sizeof(st->error), fmt, ap);
    va_end(ap);
    st_close(st);
    return 0;
}

int st_open(SafeTensors *st, const char *path) {
    memset(st, 0, sizeof(*st));
    st->fd = -1;

    st->fd = open(path, O_RDONLY);
    if (st->fd < 0) return st_fail(st, "打不开文件: %s", path);

    struct stat sb;
    if (fstat(st->fd, &sb) != 0) return st_fail(st, "fstat 失败");
    st->map_size = (size_t)sb.st_size;
    if (st->map_size < 8) return st_fail(st, "文件太小，不像 safetensors");

    // MAP_PRIVATE: 我们只读；写了也不会回写文件（不过我们不写）
    st->map = mmap(NULL, st->map_size, PROT_READ, MAP_PRIVATE, st->fd, 0);
    if (st->map == MAP_FAILED) { st->map = NULL; return st_fail(st, "mmap 失败"); }

    // 前 8 字节：小端 uint64 = 头部 JSON 长度
    // 逐字节组装而不是直接 memcpy 到 uint64，这样在大端机器上也对
    const unsigned char *p = (const unsigned char *)st->map;
    uint64_t header_len = 0;
    for (int i = 7; i >= 0; i--) header_len = (header_len << 8) | p[i];

    if (header_len == 0 || header_len + 8 > st->map_size)
        return st_fail(st, "头部长度非法: %llu", (unsigned long long)header_len);

    st->data_start = (const char *)st->map + 8 + header_len;
    size_t data_bytes = st->map_size - 8 - (size_t)header_len;

    // 解析头部 JSON
    JsonDoc *doc = calloc(1, sizeof(JsonDoc));
    if (!doc) return st_fail(st, "内存不足");
    st->doc = doc;
    if (!json_parse(doc, (const char *)st->map + 8, (size_t)header_len))
        return st_fail(st, "头部 JSON 解析失败: %s", doc->error);
    if (doc->root->type != JSON_OBJECT)
        return st_fail(st, "头部不是 JSON 对象");

    size_t nmem = doc->root->u.object.count;
    st->tensors = calloc(nmem, sizeof(StTensor));   // __metadata__ 会占一个空位，无所谓
    if (!st->tensors) return st_fail(st, "内存不足");

    for (size_t i = 0; i < nmem; i++) {
        const JsonMember *m = &doc->root->u.object.members[i];
        if (!strcmp(m->key, "__metadata__")) continue;   // 不是张量，跳过
        const JsonValue *o = m->value;
        if (o->type != JSON_OBJECT)
            return st_fail(st, "张量 '%s' 的描述不是对象", m->key);

        StTensor *t = &st->tensors[st->count];
        t->name  = m->key;
        t->dtype = parse_dtype(json_get_str(o, "dtype", NULL));
        if (t->dtype == ST_DTYPE_UNKNOWN)
            return st_fail(st, "张量 '%s' 的 dtype 不认识", m->key);

        const JsonValue *shape = json_get(o, "shape");
        if (!shape || shape->type != JSON_ARRAY)
            return st_fail(st, "张量 '%s' 缺少 shape", m->key);
        if (shape->u.array.count > ST_MAX_DIMS)
            return st_fail(st, "张量 '%s' 维度太多 (%zu)", m->key, shape->u.array.count);
        t->ndim = (int)shape->u.array.count;
        for (int d = 0; d < t->ndim; d++) {
            const JsonValue *dim = json_at(shape, (size_t)d);
            if (!dim || dim->type != JSON_NUMBER)
                return st_fail(st, "张量 '%s' 的 shape 里有非数字", m->key);
            t->shape[d] = (int64_t)dim->u.number;
        }

        const JsonValue *off = json_get(o, "data_offsets");
        if (!off || off->type != JSON_ARRAY || off->u.array.count != 2)
            return st_fail(st, "张量 '%s' 的 data_offsets 格式不对", m->key);
        size_t b = (size_t)json_at(off, 0)->u.number;
        size_t e = (size_t)json_at(off, 1)->u.number;
        if (e < b || e > data_bytes)
            return st_fail(st, "张量 '%s' 的偏移越界 [%zu, %zu)", m->key, b, e);

        t->offset = b;
        t->nbytes = e - b;
        t->data   = (const char *)st->data_start + b;

        // 一致性检查：字节数必须等于 元素数 × 单元素大小
        size_t want = (size_t)st_numel(t) * st_dtype_size(t->dtype);
        if (want != t->nbytes)
            return st_fail(st, "张量 '%s' 大小对不上: 期望 %zu 字节，实际 %zu",
                           m->key, want, t->nbytes);

        st->count++;
    }
    return 1;
}

void st_close(SafeTensors *st) {
    if (st->tensors) { free(st->tensors); st->tensors = NULL; }
    if (st->doc)     { json_free((JsonDoc *)st->doc); free(st->doc); st->doc = NULL; }
    if (st->map)     { munmap(st->map, st->map_size); st->map = NULL; }
    if (st->fd >= 0) { close(st->fd); st->fd = -1; }
    st->count = 0;
}

const StTensor *st_find(const SafeTensors *st, const char *name) {
    for (int i = 0; i < st->count; i++)
        if (!strcmp(st->tensors[i].name, name)) return &st->tensors[i];
    return NULL;
}
