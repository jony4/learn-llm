// 极简 JSON 解析器
//
// 为什么要自己写：C 没有标准 JSON 库，而我们只需要读三种文件
//   · config.json        —— 超参数，几十个字段
//   · model.safetensors  —— 头部的张量目录
//   · vocab.json         —— 15 万条词表（这个要求解析器不能太慢）
// 引入第三方库不如自己写 300 行，反正需求很窄。
//
// 设计要点：
//   1. DOM 式：一次性把整棵树建好，随用随查（不是流式回调）
//   2. Arena 分配：所有节点从一块大内存里切，释放时整块丢掉，
//      不用挨个 free，也就不会漏
//   3. 字符串会做转义还原（\n \uXXXX 等），因为 vocab.json 里全是这个
#ifndef JSON_H
#define JSON_H

#include <stddef.h>

typedef enum {
    JSON_NULL,
    JSON_BOOL,
    JSON_NUMBER,
    JSON_STRING,
    JSON_ARRAY,
    JSON_OBJECT,
} JsonType;

typedef struct JsonValue JsonValue;

typedef struct {
    const char *key;     // 已转义还原，NUL 结尾
    JsonValue  *value;
} JsonMember;

struct JsonValue {
    JsonType type;
    union {
        int    boolean;              // JSON_BOOL
        double number;               // JSON_NUMBER
        struct {                     // JSON_STRING
            const char *ptr;         // 已转义还原，NUL 结尾
            size_t      len;         // 不含结尾 NUL（可能含 \0 字节，所以要单独记长度）
        } string;
        struct {                     // JSON_ARRAY
            JsonValue *items;
            size_t     count;
        } array;
        struct {                     // JSON_OBJECT
            JsonMember *members;
            size_t      count;
        } object;
    } u;
};

// 解析结果。释放只需 json_free(&doc)，树上所有内存一起没。
typedef struct {
    JsonValue *root;
    void      *arena;    // 内部使用
    char       error[256];
    size_t     error_pos;
} JsonDoc;

// 解析。成功返回 1，失败返回 0（错误信息见 doc->error）。
// text 不需要 NUL 结尾，由 len 界定；解析后 text 可以立即释放（字符串已复制进 arena）。
int  json_parse(JsonDoc *doc, const char *text, size_t len);
void json_free(JsonDoc *doc);

// --- 查询辅助函数（找不到时返回 NULL / 默认值，不会崩） ---
const JsonValue *json_get(const JsonValue *obj, const char *key);
const char      *json_get_str(const JsonValue *obj, const char *key, const char *def);
double           json_get_num(const JsonValue *obj, const char *key, double def);
int              json_get_int(const JsonValue *obj, const char *key, int def);
int              json_get_bool(const JsonValue *obj, const char *key, int def);
const JsonValue *json_at(const JsonValue *arr, size_t i);

#endif
