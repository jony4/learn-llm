#include "sample.h"

#include <stdlib.h>

#include "ops.h"

typedef struct { float p; int i; } PI;

void sampler_init(Sampler *s, float temperature, float top_p, int top_k,
                  unsigned long long seed) {
    s->temperature = temperature;
    s->top_p = top_p;
    s->top_k = top_k;
    s->rng = seed ? seed : 0x853c49e6748fea9bULL;
}

// xorshift64*：够随机，且不依赖 libc 的 rand（不同平台行为不一致）
static float rnd(Sampler *s) {
    s->rng ^= s->rng >> 12;
    s->rng ^= s->rng << 25;
    s->rng ^= s->rng >> 27;
    return (float)((s->rng * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f;
}

static int cmp_desc(const void *a, const void *b) {
    float d = ((const PI *)b)->p - ((const PI *)a)->p;
    return d > 0 ? 1 : (d < 0 ? -1 : 0);
}

int sampler_pick(Sampler *s, float *logits, int n) {
    // --- 贪心：直接取最大 ---
    if (s->temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }

    // --- 温度：分数除以 T 再 softmax ---
    // T<1 拉大差距（更保守），T>1 拉平差距（更随机）
    float inv = 1.0f / s->temperature;
    for (int i = 0; i < n; i++) logits[i] *= inv;
    softmax_inplace(logits, n);

    // --- top-k：先选出概率最高的 k 个 ---
    // 15 万个全排序太慢，用"选择 + 局部排序"：
    // 先线性扫一遍拿到第 k 大的阈值，只对超过阈值的做排序。
    int k = (s->top_k > 0 && s->top_k < n) ? s->top_k : n;

    PI *cand = malloc((size_t)n * sizeof(PI));
    int m = 0;
    if (k < n) {
        // 用一个 k 大小的最小堆思路的简化版：先粗筛出候选再排序。
        // 概率分布极度集中，绝大多数 token 概率接近 0，粗筛后剩不了几个。
        float thresh = 0.0f;
        for (int pass = 0; pass < 2; pass++) {
            m = 0;
            for (int i = 0; i < n; i++)
                if (logits[i] > thresh) { cand[m].p = logits[i]; cand[m].i = i; m++; }
            if (m <= k * 4 || pass == 1) break;
            // 候选还太多，抬高阈值再筛一次
            qsort(cand, (size_t)m, sizeof(PI), cmp_desc);
            thresh = cand[k].p;
        }
    } else {
        for (int i = 0; i < n; i++) { cand[i].p = logits[i]; cand[i].i = i; }
        m = n;
    }
    qsort(cand, (size_t)m, sizeof(PI), cmp_desc);
    if (m > k) m = k;

    // --- top-p（核采样）：从高到低累加，够 p 就截断 ---
    float cum = 0.0f;
    int cut = m;
    if (s->top_p > 0.0f && s->top_p < 1.0f) {
        for (int i = 0; i < m; i++) {
            cum += cand[i].p;
            if (cum >= s->top_p) { cut = i + 1; break; }
        }
    } else {
        for (int i = 0; i < m; i++) cum += cand[i].p;
    }

    // --- 在剩下的候选里按概率抽 ---
    float r = rnd(s) * cum;
    float acc = 0.0f;
    int pick = cand[0].i;
    for (int i = 0; i < cut; i++) {
        acc += cand[i].p;
        if (r <= acc) { pick = cand[i].i; break; }
    }
    free(cand);
    return pick;
}
