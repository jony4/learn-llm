// safetensors 文件读取
//
// 文件格式（极简，这也是它比 pickle 安全的原因 —— 存不了代码）：
//
//   [0, 8)              小端 uint64，表示头部 JSON 的字节长度 N
//   [8, 8+N)            头部 JSON：每个张量的名字 → {dtype, shape, data_offsets}
//   [8+N, 文件末尾)      纯张量数据，一个挨一个
//
// 头部 JSON 长这样：
//   {
//     "model.embed_tokens.weight": {
//        "dtype": "BF16",
//        "shape": [151936, 1024],
//        "data_offsets": [0, 311164928]      ← 相对于数据区起点的字节区间
//     },
//     ...
//     "__metadata__": { ... }                ← 可选，不是张量，要跳过
//   }
//
// 我们用 mmap 打开文件：不真的读进内存，只建立"文件↔虚拟地址"的映射，
// 访问到哪一页操作系统才去读哪一页。所以打开 1.4 GB 的文件是瞬间的。
#ifndef SAFETENSORS_H
#define SAFETENSORS_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
    ST_DTYPE_UNKNOWN = 0,
    ST_BF16, ST_F16, ST_F32, ST_F64,
    ST_I8, ST_U8, ST_I16, ST_I32, ST_I64, ST_BOOL,
} StDtype;

#define ST_MAX_DIMS 8

typedef struct {
    const char *name;                 // 指向 arena，NUL 结尾
    StDtype     dtype;
    int         ndim;
    int64_t     shape[ST_MAX_DIMS];
    size_t      offset;               // 相对数据区起点
    size_t      nbytes;
    const void *data;                 // 直接指向 mmap 里的位置，免拷贝
} StTensor;

typedef struct {
    int         fd;
    void       *map;                  // mmap 起点（整个文件）
    size_t      map_size;
    const void *data_start;           // = map + 8 + header_len
    StTensor   *tensors;
    int         count;
    void       *doc;                  // 内部持有的 JsonDoc，名字字符串在里面
    char        error[256];
} SafeTensors;

int  st_open(SafeTensors *st, const char *path);
void st_close(SafeTensors *st);

// 按名字查张量，找不到返回 NULL
const StTensor *st_find(const SafeTensors *st, const char *name);

const char *st_dtype_name(StDtype d);
size_t      st_dtype_size(StDtype d);

// 张量元素总数
int64_t st_numel(const StTensor *t);

#endif
