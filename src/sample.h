// 采样：从 15 万个 logits 里挑出下一个 token
#ifndef SAMPLE_H
#define SAMPLE_H

typedef struct {
    float temperature;   // 0 = 贪心（每次选最高分）
    float top_p;         // 核采样：只在累计概率前 p 的候选里抽
    int   top_k;         // 只保留分数最高的 k 个（0 = 不限）
    unsigned long long rng;
} Sampler;

void sampler_init(Sampler *s, float temperature, float top_p, int top_k,
                  unsigned long long seed);

// 会就地修改 logits（做 softmax 等），调用后 logits 内容不再是原始分数
int  sampler_pick(Sampler *s, float *logits, int n);

#endif
