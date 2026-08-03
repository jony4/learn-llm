// 步骤 E 验收：完整 28 层前向
//
// 这是全项目最硬的一条验收标准：
//   预测出的 token id 必须和 PyTorch【完全相同】（同一个整数，不是"误差小"）。
//
// 用法:  ./test_forward <模型目录>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/config.h"
#include "../src/model.h"
#include "../src/safetensors.h"
#include "../src/tokenizer.h"
#include "../src/weights.h"

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : "../models/Qwen3-0.6B";
    char err[256];

    Config cfg;
    if (!config_load(&cfg, dir, err, sizeof(err))) { fprintf(stderr, "%s\n", err); return 1; }

    char path[1024];
    snprintf(path, sizeof(path), "%s/model.safetensors", dir);
    SafeTensors st;
    if (!st_open(&st, path)) { fprintf(stderr, "%s\n", st.error); return 1; }

    Weights w;
    if (!weights_load(&w, &cfg, &st, err, sizeof(err))) { fprintf(stderr, "%s\n", err); return 1; }

    RunState s;
    if (!runstate_init(&s, &cfg, err, sizeof(err))) { fprintf(stderr, "%s\n", err); return 1; }

    Tokenizer tk;
    if (!tokenizer_load(&tk, dir, err, sizeof(err))) { fprintf(stderr, "%s\n", err); return 1; }

    FILE *f = fopen("ref/forward_cases.txt", "r");
    if (!f) {
        fprintf(stderr, "打不开 ref/forward_cases.txt —— 先跑 "
                        "`python tests/dump_ref.py forward`\n");
        return 1;
    }

    printf("========================================================================\n");
    printf("步骤 E  完整前向对拍（28 层 + lm_head）\n");
    printf("========================================================================\n\n");

    static char line[16384];
    int total = 0, fail = 0;

    while (fgets(line, sizeof(line), f)) {
        // 格式: <n> <id...> \t <期望id> <期望logit> \t <前5个id>
        char *t1 = strchr(line, '\t');
        if (!t1) continue;
        *t1 = 0;
        char *t2 = strchr(t1 + 1, '\t');
        if (!t2) continue;
        *t2 = 0;

        int ids[4096], n = 0;
        char *p = strtok(line, " ");
        int declared = p ? atoi(p) : 0;
        while ((p = strtok(NULL, " ")) && n < 4096) ids[n++] = atoi(p);
        if (n != declared) continue;

        int want_id;
        double want_logit;
        sscanf(t1 + 1, "%d %lf", &want_id, &want_logit);

        // 期望的 top-5
        int top5[5], n5 = 0;
        p = strtok(t2 + 1, " \n");
        while (p && n5 < 5) { top5[n5++] = atoi(p); p = strtok(NULL, " \n"); }

        // --- 跑完整前向 ---
        // KV Cache 每条用例都要清空，否则会串到上一条的历史
        memset(s.k_cache, 0, (size_t)cfg.n_layers * cfg.max_seq_len * cfg.kv_dim * sizeof(float));
        memset(s.v_cache, 0, (size_t)cfg.n_layers * cfg.max_seq_len * cfg.kv_dim * sizeof(float));
        for (int i = 0; i < n; i++) forward(&s, &cfg, &w, ids[i], i);

        // argmax
        int best = 0;
        for (int i = 1; i < cfg.vocab_size; i++) if (s.logits[i] > s.logits[best]) best = i;

        // C 端的 top-5（选择排序，只要前 5 个）
        int got5[5];
        {
            float *tmp = malloc((size_t)cfg.vocab_size * sizeof(float));
            memcpy(tmp, s.logits, (size_t)cfg.vocab_size * sizeof(float));
            for (int r = 0; r < 5; r++) {
                int b = 0;
                for (int i = 1; i < cfg.vocab_size; i++) if (tmp[i] > tmp[b]) b = i;
                got5[r] = b;
                tmp[b] = -1e30f;
            }
            free(tmp);
        }

        char txt[256];
        int tl = tokenizer_decode_one(&tk, best, txt, (int)sizeof(txt), 0);
        txt[tl] = 0;

        total++;
        int id_ok = (best == want_id);
        double dlogit = fabs((double)s.logits[best] - want_logit);
        int top5_ok = 1;
        for (int i = 0; i < n5; i++) if (got5[i] != top5[i]) { top5_ok = 0; break; }

        printf("  %s %d tokens → id %d %-12s logit C=%.4f ref=%.4f (差 %.2e) top5 %s\n",
               (id_ok && top5_ok) ? "✓" : "✗", n, best, txt,
               (double)s.logits[best], want_logit, dlogit,
               top5_ok ? "一致" : "不一致");
        if (!id_ok) {
            printf("      ✗ argmax 不同！C=%d, PyTorch=%d\n", best, want_id);
            fail++;
        } else if (!top5_ok) {
            printf("      C   top5: ");
            for (int i = 0; i < 5; i++) printf("%d ", got5[i]);
            printf("\n      ref top5: ");
            for (int i = 0; i < n5; i++) printf("%d ", top5[i]);
            printf("\n");
            fail++;
        }
    }
    fclose(f);

    printf("\n========================================================================\n");
    if (!fail) printf("步骤 E 通过：%d 条用例的预测 token 与 PyTorch 完全一致。\n", total);
    else       printf("步骤 E 失败：%d / %d 条不一致。\n", fail, total);
    printf("========================================================================\n");

    tokenizer_free(&tk);
    runstate_free(&s);
    weights_free(&w);
    st_close(&st);
    return fail ? 1 : 0;
}
