// 步骤 F 验收：分词器与 Python 对拍
//
// 用法:  ./test_tokenizer <模型目录> <用例文件>
// 用例文件每行一条：  <token数> <id1> <id2> ... <TAB> <原文（\n 已转义）>
// 由 tests/dump_ref.py tok 生成。
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/tokenizer.h"

#define MAX_IDS 4096

// 把用例文件里的 \n \t \\ 还原成真实字符
static void unescape(char *s) {
    char *r = s, *w = s;
    while (*r) {
        if (*r == '\\' && r[1]) {
            r++;
            switch (*r) {
                case 'n': *w++ = '\n'; break;
                case 't': *w++ = '\t'; break;
                case 'r': *w++ = '\r'; break;
                case '\\': *w++ = '\\'; break;
                default: *w++ = '\\'; *w++ = *r; break;
            }
            r++;
        } else *w++ = *r++;
    }
    *w = 0;
}

int main(int argc, char **argv) {
    const char *dir  = argc > 1 ? argv[1] : "../models/Qwen3-0.6B";
    const char *cases = argc > 2 ? argv[2] : "ref/tok_cases.txt";
    char err[256];

    Tokenizer tk;
    if (!tokenizer_load(&tk, dir, err, sizeof(err))) { fprintf(stderr, "%s\n", err); return 1; }

    FILE *f = fopen(cases, "r");
    if (!f) {
        fprintf(stderr, "打不开 %s —— 先跑 `python tests/dump_ref.py tok`\n", cases);
        return 1;
    }

    printf("========================================================================\n");
    printf("步骤 F  分词器对拍（标准答案 = Python tokenizers）\n");
    printf("========================================================================\n\n");

    static char line[64 * 1024];
    int total = 0, fail_enc = 0, fail_dec = 0;
    int ids[MAX_IDS], ref[MAX_IDS];

    while (fgets(line, sizeof(line), f)) {
        char *tab = strchr(line, '\t');
        if (!tab) continue;
        *tab = 0;
        char *text = tab + 1;
        text[strcspn(text, "\n")] = 0;
        unescape(text);

        // 解析期望的 id 序列
        int n_ref = 0;
        char *tokp = strtok(line, " ");
        int declared = tokp ? atoi(tokp) : 0;
        while ((tokp = strtok(NULL, " ")) && n_ref < MAX_IDS) ref[n_ref++] = atoi(tokp);
        if (n_ref != declared) continue;

        total++;

        // --- 编码 ---
        int n = tokenizer_encode(&tk, text, 1, ids, MAX_IDS);
        int same = (n == n_ref);
        if (same) for (int i = 0; i < n; i++) if (ids[i] != ref[i]) { same = 0; break; }

        if (!same) {
            fail_enc++;
            if (fail_enc <= 6) {
                printf("  ✗ 编码不符: \"%s\"\n", text);
                printf("      C 端  (%d): ", n);
                for (int i = 0; i < n && i < 24; i++) printf("%d ", ids[i]);
                printf("\n      Python(%d): ", n_ref);
                for (int i = 0; i < n_ref && i < 24; i++) printf("%d ", ref[i]);
                printf("\n");
            }
            continue;
        }

        // --- 解码回原文 ---
        char out[64 * 1024];
        int olen = 0;
        for (int i = 0; i < n; i++)
            olen += tokenizer_decode_one(&tk, ids[i], out + olen,
                                         (int)sizeof(out) - olen, 0);
        out[olen] = 0;
        if (strcmp(out, text) != 0) {
            fail_dec++;
            if (fail_dec <= 4)
                printf("  ✗ 解码不符:\n      原文 \"%s\"\n      还原 \"%s\"\n", text, out);
        }
    }
    fclose(f);

    printf("  用例 %d 条\n", total);
    printf("  %s 编码一致 %d / %d\n", fail_enc ? "✗" : "✓", total - fail_enc, total);
    printf("  %s 解码还原 %d / %d\n", fail_dec ? "✗" : "✓",
           total - fail_enc - fail_dec, total - fail_enc);

    printf("\n========================================================================\n");
    if (!fail_enc && !fail_dec) printf("步骤 F 通过：分词结果与 Python 完全一致。\n");
    else printf("步骤 F 失败：编码错 %d 条，解码错 %d 条。\n", fail_enc, fail_dec);
    printf("========================================================================\n");

    tokenizer_free(&tk);
    return (fail_enc || fail_dec) ? 1 : 0;
}
