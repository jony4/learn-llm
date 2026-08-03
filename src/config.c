#include "config.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"

// 把整个文件读进内存。返回 malloc 的缓冲，长度写入 *len_out。
static char *read_file(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0) { fclose(f); return NULL; }
    char *buf = malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    fclose(f);
    buf[n] = '\0';
    if (len_out) *len_out = (size_t)n;
    return buf;
}

int config_load(Config *c, const char *model_dir, char *err, int errsz) {
    memset(c, 0, sizeof(*c));

    char path[1024];
    snprintf(path, sizeof(path), "%s/config.json", model_dir);

    size_t len = 0;
    char *text = read_file(path, &len);
    if (!text) { snprintf(err, errsz, "读不到 %s", path); return 0; }

    JsonDoc doc;
    if (!json_parse(&doc, text, len)) {
        snprintf(err, errsz, "config.json 解析失败: %s", doc.error);
        free(text);
        return 0;
    }
    const JsonValue *r = doc.root;

    c->hidden_size       = json_get_int(r, "hidden_size", 0);
    c->n_layers          = json_get_int(r, "num_hidden_layers", 0);
    c->n_heads           = json_get_int(r, "num_attention_heads", 0);
    c->n_kv_heads        = json_get_int(r, "num_key_value_heads", 0);
    c->head_dim          = json_get_int(r, "head_dim", 0);
    c->intermediate_size = json_get_int(r, "intermediate_size", 0);
    c->vocab_size        = json_get_int(r, "vocab_size", 0);
    c->max_position      = json_get_int(r, "max_position_embeddings", 0);
    c->rope_theta        = (float)json_get_num(r, "rope_theta", 10000.0);
    c->rms_eps           = (float)json_get_num(r, "rms_norm_eps", 1e-6);
    c->tie_word_embeddings = json_get_bool(r, "tie_word_embeddings", 0);

    // 只支持这一种架构，读到别的直接拒绝 —— 与其算出垃圾，不如早点报错
    const char *mt = json_get_str(r, "model_type", "");
    if (strcmp(mt, "qwen3") != 0) {
        snprintf(err, errsz, "只支持 model_type=qwen3，实际是 '%s'", mt);
        json_free(&doc);
        free(text);
        return 0;
    }

    json_free(&doc);
    free(text);

    // 必填项检查
    if (c->hidden_size <= 0 || c->n_layers <= 0 || c->n_heads <= 0 ||
        c->n_kv_heads <= 0 || c->head_dim <= 0 || c->intermediate_size <= 0 ||
        c->vocab_size <= 0) {
        snprintf(err, errsz, "config.json 缺少必要字段或值非法");
        return 0;
    }
    if (c->n_heads % c->n_kv_heads != 0) {
        snprintf(err, errsz, "n_heads(%d) 不能被 n_kv_heads(%d) 整除",
                 c->n_heads, c->n_kv_heads);
        return 0;
    }

    // 派生量
    c->q_dim       = c->n_heads * c->head_dim;
    c->kv_dim      = c->n_kv_heads * c->head_dim;
    c->kv_mul      = c->n_heads / c->n_kv_heads;
    c->attn_scale  = 1.0f / sqrtf((float)c->head_dim);
    c->max_seq_len = 2048;                       // 默认值，命令行可覆盖

    return 1;
}

void config_print(const Config *c) {
    printf("模型配置\n");
    printf("  hidden_size        %d\n", c->hidden_size);
    printf("  n_layers           %d\n", c->n_layers);
    printf("  n_heads            %d      (q_dim  = %d)\n", c->n_heads, c->q_dim);
    printf("  n_kv_heads         %d      (kv_dim = %d, GQA 分组 %d:1)\n",
           c->n_kv_heads, c->kv_dim, c->kv_mul);
    printf("  head_dim           %d\n", c->head_dim);
    printf("  intermediate_size  %d\n", c->intermediate_size);
    printf("  vocab_size         %d\n", c->vocab_size);
    printf("  rope_theta         %.0f\n", (double)c->rope_theta);
    printf("  rms_eps            %g\n", (double)c->rms_eps);
    printf("  tie_word_embed     %s\n", c->tie_word_embeddings ? "true" : "false");
    printf("  attn_scale         %.8f  (= 1/sqrt(%d))\n",
           (double)c->attn_scale, c->head_dim);

    if (c->q_dim != c->hidden_size) {
        printf("\n  ⚠ n_heads*head_dim = %d != hidden_size = %d\n",
               c->q_dim, c->hidden_size);
        printf("    所以 q_proj 是 [%d,%d] 升维、o_proj 是 [%d,%d] 降维。\n",
               c->q_dim, c->hidden_size, c->hidden_size, c->q_dim);
    }
}
