#include "server.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "json.h"

#define MAX_BODY (4 * 1024 * 1024)
#define MAX_PROMPT_TOKENS 8192

// ============================================================================
// 小工具
// ============================================================================

static int send_all(int fd, const char *buf, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t k = send(fd, buf + off, n - off, 0);
        if (k <= 0) {
            if (k < 0 && errno == EINTR) continue;
            return 0;
        }
        off += (size_t)k;
    }
    return 1;
}

static int send_str(int fd, const char *s) { return send_all(fd, s, strlen(s)); }

// 把字符串按 JSON 规则转义写进 buf。中文按原样输出（UTF-8 合法，不用 \u 转）。
static int json_escape(char *out, int outsz, const char *s, int len) {
    int o = 0;
    for (int i = 0; i < len && o < outsz - 8; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  out[o++] = '\\'; out[o++] = '"';  break;
            case '\\': out[o++] = '\\'; out[o++] = '\\'; break;
            case '\n': out[o++] = '\\'; out[o++] = 'n';  break;
            case '\r': out[o++] = '\\'; out[o++] = 'r';  break;
            case '\t': out[o++] = '\\'; out[o++] = 't';  break;
            default:
                if (c < 0x20) o += snprintf(out + o, (size_t)(outsz - o), "\\u%04x", c);
                else out[o++] = (char)c;
        }
    }
    out[o] = 0;
    return o;
}

static void http_error(int fd, int code, const char *msg) {
    char body[512], hdr[256];
    snprintf(body, sizeof(body),
             "{\"error\":{\"message\":\"%s\",\"type\":\"invalid_request_error\"}}", msg);
    snprintf(hdr, sizeof(hdr),
             "HTTP/1.1 %d Error\r\nContent-Type: application/json\r\n"
             "Access-Control-Allow-Origin: *\r\n"
             "Content-Length: %zu\r\nConnection: close\r\n\r\n", code, strlen(body));
    send_str(fd, hdr);
    send_str(fd, body);
}

static void http_json(int fd, const char *body) {
    char hdr[256];
    snprintf(hdr, sizeof(hdr),
             "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
             "Access-Control-Allow-Origin: *\r\n"
             "Content-Length: %zu\r\nConnection: close\r\n\r\n", strlen(body));
    send_str(fd, hdr);
    send_str(fd, body);
}

// ============================================================================
// 流式输出（SSE）
// ============================================================================

typedef struct {
    int         fd;
    int         stream;
    const char *id;
    const char *model;
    long        created;
    char       *acc;        // 非流式时累积全文
    int         acc_len, acc_cap;
    int         first_chunk;
    int         alive;
    int         verbose;
} StreamCtx;

static void sse_send_delta(StreamCtx *c, const char *text, int len) {
    char esc[2048], buf[4096];
    json_escape(esc, sizeof(esc), text, len);
    int n = snprintf(buf, sizeof(buf),
        "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
        "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{%s\"content\":\"%s\"},"
        "\"finish_reason\":null}]}\n\n",
        c->id, c->created, c->model,
        c->first_chunk ? "\"role\":\"assistant\"," : "", esc);
    c->first_chunk = 0;
    if (!send_all(c->fd, buf, (size_t)n)) c->alive = 0;
}

// 生成回调：每吐一个 token 就走这里
static int on_token(void *ctx, const char *text, int len, int token_id) {
    (void)token_id;
    StreamCtx *c = (StreamCtx *)ctx;
    if (len <= 0) return c->alive;

    if (c->verbose) { fwrite(text, 1, (size_t)len, stdout); fflush(stdout); }

    if (c->stream) {
        sse_send_delta(c, text, len);
    } else {
        if (c->acc_len + len + 1 > c->acc_cap) {
            c->acc_cap = (c->acc_cap ? c->acc_cap * 2 : 4096) + len;
            c->acc = realloc(c->acc, (size_t)c->acc_cap);
        }
        memcpy(c->acc + c->acc_len, text, (size_t)len);
        c->acc_len += len;
        c->acc[c->acc_len] = 0;
    }
    return c->alive;
}

// ============================================================================
// /v1/chat/completions
// ============================================================================

static void handle_chat(ServerCtx *sc, int fd, const char *body, size_t blen) {
    JsonDoc doc;
    if (!json_parse(&doc, body, blen)) { http_error(fd, 400, "请求体不是合法 JSON"); return; }

    const JsonValue *msgs = json_get(doc.root, "messages");
    if (!msgs || msgs->type != JSON_ARRAY || msgs->u.array.count == 0) {
        http_error(fd, 400, "缺少 messages");
        json_free(&doc);
        return;
    }

    // --- 参数 ---
    float temperature = (float)json_get_num(doc.root, "temperature", 0.7);
    float top_p       = (float)json_get_num(doc.root, "top_p", 0.8);
    int   top_k       = json_get_int(doc.root, "top_k", 20);
    int   max_tokens  = json_get_int(doc.root, "max_tokens", sc->default_max_tokens);
    int   stream      = json_get_bool(doc.root, "stream", 0);
    int   seed        = json_get_int(doc.root, "seed", 0);
    if (max_tokens <= 0 || max_tokens > 8192) max_tokens = sc->default_max_tokens;

    // --- 渲染对话模板 ---
    ChatMessage cm[MAX_MESSAGES];
    int n = 0;
    for (size_t i = 0; i < msgs->u.array.count && n < MAX_MESSAGES; i++) {
        const JsonValue *m = json_at(msgs, i);
        const char *role = json_get_str(m, "role", NULL);
        const char *content = json_get_str(m, "content", NULL);
        if (!role || !content) continue;        // content 也可能是数组（多模态），这里不支持
        cm[n].role = role;
        cm[n].content = content;
        n++;
    }
    if (n == 0) { http_error(fd, 400, "messages 里没有有效条目"); json_free(&doc); return; }

    static char prompt[512 * 1024];
    int plen = chat_render(prompt, sizeof(prompt), cm, n, 1, sc->enable_thinking);
    if (plen < 0) { http_error(fd, 400, "提示词太长"); json_free(&doc); return; }

    static int ids[MAX_PROMPT_TOKENS];
    int n_ids = tokenizer_encode(sc->tk, prompt, 1, ids, MAX_PROMPT_TOKENS);
    if (n_ids >= sc->cfg->max_seq_len) {
        http_error(fd, 400, "提示词超出上下文长度");
        json_free(&doc);
        return;
    }
    if (n_ids + max_tokens > sc->cfg->max_seq_len)
        max_tokens = sc->cfg->max_seq_len - n_ids - 1;

    if (sc->verbose)
        printf("\n[请求] %d 条消息 → %d tokens, max_new=%d, temp=%.2f, stream=%d\n",
               n, n_ids, max_tokens, (double)temperature, stream);

    // --- 准备响应 ---
    char rid[64];
    long created = (long)time(NULL);
    snprintf(rid, sizeof(rid), "chatcmpl-%lx", (unsigned long)created ^ (unsigned long)n_ids);

    StreamCtx sctx = { .fd = fd, .stream = stream, .id = rid, .model = sc->model_name,
                       .created = created, .first_chunk = 1, .alive = 1,
                       .verbose = sc->verbose };

    if (stream) {
        send_str(fd,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\nConnection: close\r\n"
            "Access-Control-Allow-Origin: *\r\n\r\n");
    }

    // --- 生成 ---
    Sampler sp;
    sampler_init(&sp, temperature, top_p, top_k,
                 seed ? (unsigned long long)seed : (unsigned long long)created);

    GenStats st;
    generate(sc->rs, sc->cfg, sc->w, sc->tk, &sp, ids, n_ids, max_tokens,
             on_token, &sctx, &st);

    if (sc->verbose)
        printf("\n[完成] prefill %d tok / %.2fs (%.0f tok/s), "
               "decode %d tok / %.2fs (%.1f tok/s)\n",
               st.n_prompt, st.prefill_sec, st.n_prompt / (st.prefill_sec + 1e-9),
               st.n_generated, st.decode_sec, st.n_generated / (st.decode_sec + 1e-9));

    // --- 收尾 ---
    const char *finish = st.stopped_by_eos ? "stop" : "length";
    if (stream) {
        char buf[512];
        int k = snprintf(buf, sizeof(buf),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
            "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{},"
            "\"finish_reason\":\"%s\"}]}\n\ndata: [DONE]\n\n",
            rid, created, sc->model_name, finish);
        send_all(fd, buf, (size_t)k);
    } else {
        int esc_cap = sctx.acc_len * 6 + 64;
        char *esc = malloc((size_t)esc_cap);
        json_escape(esc, esc_cap, sctx.acc ? sctx.acc : "", sctx.acc_len);

        int cap = esc_cap + 1024;
        char *resp = malloc((size_t)cap);
        snprintf(resp, (size_t)cap,
            "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,"
            "\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
            "\"content\":\"%s\"},\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
            "\"total_tokens\":%d}}",
            rid, created, sc->model_name, esc, finish,
            st.n_prompt, st.n_generated, st.n_prompt + st.n_generated);
        http_json(fd, resp);
        free(esc); free(resp);
    }

    free(sctx.acc);
    json_free(&doc);
}

// ============================================================================
// 请求分发
// ============================================================================

static void handle_conn(ServerCtx *sc, int fd) {
    static char req[MAX_BODY + 8192];
    size_t got = 0, header_end = 0;

    // 读到 header 结束
    while (got < sizeof(req) - 1) {
        ssize_t k = recv(fd, req + got, sizeof(req) - 1 - got, 0);
        if (k <= 0) return;
        got += (size_t)k;
        req[got] = 0;
        char *p = strstr(req, "\r\n\r\n");
        if (p) { header_end = (size_t)(p - req) + 4; break; }
    }
    if (!header_end) return;

    // Content-Length
    size_t content_len = 0;
    for (char *p = req; p < req + header_end; p++) {
        if ((p == req || p[-1] == '\n') && !strncasecmp(p, "Content-Length:", 15))
            { content_len = (size_t)strtoul(p + 15, NULL, 10); break; }
    }
    // 读完 body
    while (got < header_end + content_len && got < sizeof(req) - 1) {
        ssize_t k = recv(fd, req + got, sizeof(req) - 1 - got, 0);
        if (k <= 0) break;
        got += (size_t)k;
    }
    req[got] = 0;

    char method[16] = {0}, url[256] = {0};
    sscanf(req, "%15s %255s", method, url);

    if (!strcmp(method, "OPTIONS")) {                 // CORS 预检
        send_str(fd, "HTTP/1.1 204 No Content\r\n"
                     "Access-Control-Allow-Origin: *\r\n"
                     "Access-Control-Allow-Methods: POST, GET, OPTIONS\r\n"
                     "Access-Control-Allow-Headers: *\r\n"
                     "Content-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    }
    if (!strcmp(method, "GET") && !strcmp(url, "/health")) {
        http_json(fd, "{\"status\":\"ok\"}");
        return;
    }
    if (!strcmp(method, "GET") && !strncmp(url, "/v1/models", 10)) {
        char buf[512];
        snprintf(buf, sizeof(buf),
            "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
            "\"created\":0,\"owned_by\":\"local\"}]}", sc->model_name);
        http_json(fd, buf);
        return;
    }
    if (!strcmp(method, "POST") && strstr(url, "/chat/completions")) {
        handle_chat(sc, fd, req + header_end, content_len);
        return;
    }
    http_error(fd, 404, "未知路径");
}

int server_run(ServerCtx *sc, const char *host, int port) {
    signal(SIGPIPE, SIG_IGN);                          // 客户端断开时别让进程退出

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { perror("socket"); return 1; }
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((unsigned short)port);
    addr.sin_addr.s_addr = inet_addr(host);

    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) < 0) { perror("bind"); return 1; }
    if (listen(srv, 16) < 0) { perror("listen"); return 1; }

    printf("\n服务已启动: http://%s:%d\n", host, port);
    printf("  POST /v1/chat/completions   （支持 stream=true）\n");
    printf("  GET  /v1/models\n");
    printf("  GET  /health\n\n");
    printf("试一下:\n");
    printf("  curl http://%s:%d/v1/chat/completions -H 'Content-Type: application/json' \\\n"
           "    -d '{\"model\":\"%s\",\"messages\":[{\"role\":\"user\",\"content\":\"你好\"}]}'\n\n",
           host, port, sc->model_name);

    for (;;) {
        struct sockaddr_in cli;
        socklen_t clen = sizeof(cli);
        int fd = accept(srv, (struct sockaddr *)&cli, &clen);
        if (fd < 0) { if (errno == EINTR) continue; perror("accept"); break; }
        int nodelay = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        handle_conn(sc, fd);
        close(fd);
    }
    close(srv);
    return 0;
}
