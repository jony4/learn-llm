# 从零实现 Qwen3-0.6B 推理
#
# make            编译主程序和测试
# make run        跑主程序
# make test       跑算子对拍测试（需先 make ref）
# make ref        用 PyTorch 生成参考数值
# make clean

CC      := cc
CFLAGS  := -std=c11 -O2 -g -Wall -Wextra -Wshadow -Wconversion -Wno-sign-conversion
LDFLAGS := -lm

# matmul 后端: accelerate（Apple BLAS）| gcd（多线程）| naive（朴素循环）
BACKEND ?= accelerate
ifeq ($(BACKEND),accelerate)
  CFLAGS  += -DUSE_ACCELERATE -DACCELERATE_NEW_LAPACK
  LDFLAGS += -framework Accelerate
else ifeq ($(BACKEND),gcd)
  CFLAGS  += -DUSE_GCD
endif

MODEL   ?= ../models/Qwen3-0.6B
PYTHON  ?= python

# 除 main.c 外的所有源文件，主程序和测试共用
LIB_SRC := src/json.c src/config.c src/safetensors.c src/weights.c src/ops.c \
           src/model.c src/tokenizer.c src/sample.c src/chat.c src/server.c
LIB_OBJ := $(LIB_SRC:.c=.o)

.PHONY: all run test ref clean

all: qwen3 test_ops test_layer test_tokenizer test_forward

qwen3: $(LIB_OBJ) src/main.o
	$(CC) $^ -o $@ $(LDFLAGS)

test_ops: $(LIB_OBJ) tests/test_ops.o
	$(CC) $^ -o $@ $(LDFLAGS)

test_layer: $(LIB_OBJ) tests/test_layer.o
	$(CC) $^ -o $@ $(LDFLAGS)

test_tokenizer: $(LIB_OBJ) tests/test_tokenizer.o
	$(CC) $^ -o $@ $(LDFLAGS)

test_forward: $(LIB_OBJ) tests/test_forward.o
	$(CC) $^ -o $@ $(LDFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

run: qwen3
	./qwen3 $(MODEL)

ref:
	$(PYTHON) tests/dump_ref.py ops
	$(PYTHON) tests/dump_ref.py layer
	$(PYTHON) tests/dump_ref.py tok
	$(PYTHON) tests/dump_ref.py forward

test: all
	./test_ops $(MODEL)
	@echo
	./test_layer $(MODEL)
	@echo
	./test_forward $(MODEL)
	@echo
	./test_tokenizer $(MODEL) ref/tok_cases.txt

clean:
	rm -f $(LIB_OBJ) src/main.o tests/*.o qwen3 test_ops test_layer test_tokenizer test_forward test_tokenizer
