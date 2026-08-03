// 模型超参数：从 config.json 读进来的只读配置
#ifndef CONFIG_H
#define CONFIG_H

typedef struct {
    // --- 直接来自 config.json ---
    int   hidden_size;         // 1024   残差流宽度
    int   n_layers;            // 28
    int   n_heads;             // 16     Q 的头数
    int   n_kv_heads;          // 8      K/V 的头数（GQA）
    int   head_dim;            // 128
    int   intermediate_size;   // 3072   MLP 中间层
    int   vocab_size;          // 151936
    int   max_position;        // 40960  模型支持的上限
    float rope_theta;          // 1e6
    float rms_eps;             // 1e-6
    int   tie_word_embeddings; // 1

    // --- 派生量，加载时算好，避免到处重复计算 ---
    // 之所以要单独存，是因为这个模型 n_heads*head_dim (2048) != hidden_size (1024)，
    // 到处现算极易写错。
    int   q_dim;               // n_heads * head_dim     = 2048
    int   kv_dim;              // n_kv_heads * head_dim  = 1024
    int   kv_mul;              // n_heads / n_kv_heads   = 2  GQA 分组大小
    float attn_scale;          // 1/sqrt(head_dim)

    // --- 运行期选择，不来自文件 ---
    int   max_seq_len;         // 实际分配的 KV Cache 长度，可远小于 max_position
} Config;

// 从 <dir>/config.json 读取。成功返回 1；失败返回 0 并把原因写进 err。
int config_load(Config *c, const char *model_dir, char *err, int errsz);

void config_print(const Config *c);

#endif
