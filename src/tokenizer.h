// 字节级 BPE 分词器
//
// 完整还原 HuggingFace tokenizers 的三层流水线：
//
//   1. 预切分（pre-tokenizer）
//      用一个正则把文本切成小片，BPE 合并【不允许跨片】。
//      规则（来自 tokenizer.json）：
//        (?i:'s|'t|'re|'ve|'m|'ll|'d)      英文缩写
//        | [^\r\n\p{L}\p{N}]?\p{L}+        可选一个前导符号 + 一串字母
//        | \p{N}                           单个数字（所以数字总是逐位拆开）
//        | ?[^\s\p{L}\p{N}]+[\r\n]*        可选空格 + 一串标点
//        | \s*[\r\n]+                      换行
//        | \s+(?!\S)                       结尾空白
//        | \s+                             其他空白
//      C 里没有支持 \p{L} 的正则库，所以手写扫描器 + Unicode 字母/数字分类表。
//
//   2. 字节级编码（ByteLevel）
//      把每个字节映射到一个"可打印字符"，于是 "你" 的 3 个字节变成 'ä½ł'。
//      好处：任何字节序列都能表示，永远不会遇到未知字符。
//
//   3. BPE 合并
//      反复找出排名最靠前（rank 最小）的相邻对并合并，直到无可合并。
#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <stddef.h>

typedef struct HashMap HashMap;

typedef struct {
    char   **id2str;      // [vocab] 每个 id 对应的字符串（普通 token 是字节级编码形式）
    int     *id2len;
    unsigned char *is_special;
    int      vocab_size;

    HashMap *str2id;      // 字符串 → id
    HashMap *merge_rank;  // "A B" → 合并优先级（越小越先合并）

    int     *special_ids; // 特殊 token 的 id 列表，编码时用于扫描
    int      n_special;

    // 字节级映射表
    unsigned int byte2cp[256];   // 字节 → 码点
    short        cp2byte[512];   // 码点 → 字节（-1 表示不是有效映射）

    void    *arena;       // 所有字符串的存放处
} Tokenizer;

int  tokenizer_load(Tokenizer *tk, const char *model_dir, char *err, int errsz);
void tokenizer_free(Tokenizer *tk);

// 编码。allow_special=1 时会识别文本里的 <|im_start|> 之类并转成对应 id。
// 返回写入的 token 数；超出 max_ids 会截断。
int tokenizer_encode(const Tokenizer *tk, const char *text, int allow_special,
                     int *ids, int max_ids);

// 单个 token 解码成原始字节，追加写入 buf。返回写入长度。
// skip_special=1 时特殊 token 输出空串。
int tokenizer_decode_one(const Tokenizer *tk, int id, char *buf, int bufsz,
                         int skip_special);

int tokenizer_id_of(const Tokenizer *tk, const char *literal);

#endif
