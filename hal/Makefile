# Qwen4-35B-A3B Apple7 (M1 Max) Metal + ANE HAL Makefile

CXX := clang++
AR  := ar
METAL := xcrun -sdk macosx metal
METALLIB := xcrun -sdk macosx metallib

BUILD_DIR := build
KERNEL_DIR := kernels
SRC_DIR := src
INC_DIR := include

CXXFLAGS := -std=c++20 -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter \
            -I$(INC_DIR) -I$(SRC_DIR) -I$(KERNEL_DIR)
METALFLAGS := -std=metal3.2 -O3 -ffast-math -Wall -Wextra -I$(KERNEL_DIR)

KERNELS := quant_dequant qwen4_hc_ple qwen4_gdn qwen4_qsa qwen4_moe_dflash draft qwen4_rows inkling inkling_draft
AIRS := $(patsubst %,$(BUILD_DIR)/%.air,$(KERNELS))
METALLIB_OUT := $(BUILD_DIR)/qwen4.metallib

ENGINE_OBJS := $(BUILD_DIR)/qwen4_engine.o $(BUILD_DIR)/inkling_engine.o $(BUILD_DIR)/inkling_loader.o $(BUILD_DIR)/inkling_draft.o $(BUILD_DIR)/hal_capi.o
ALL_OBJS := $(BUILD_DIR)/gguf_loader.o $(BUILD_DIR)/ane_prefill.o $(ENGINE_OBJS)
LIB_OUT := $(BUILD_DIR)/libqwen4_hal.a

.PHONY: all shaders engine_objs lib clean test-topk test-residency test-decode test-expert-cache test-inkling test-draft test-rows

all: shaders engine_objs

shaders: $(METALLIB_OUT)

engine_objs: $(ENGINE_OBJS)

lib: $(METALLIB_OUT) $(LIB_OUT)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.air: $(KERNEL_DIR)/%.metal $(KERNEL_DIR)/qwen4_common.h $(KERNEL_DIR)/qwen4_abi.h $(KERNEL_DIR)/inkling_abi.h $(KERNEL_DIR)/inkling_draft_abi.h | $(BUILD_DIR)
	$(METAL) $(METALFLAGS) -c $< -o $@

$(METALLIB_OUT): $(AIRS)
	$(METALLIB) $(AIRS) -o $@

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.mm $(INC_DIR)/*.h $(SRC_DIR)/*.hpp $(KERNEL_DIR)/qwen4_abi.h $(KERNEL_DIR)/inkling_abi.h $(KERNEL_DIR)/inkling_draft_abi.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(LIB_OUT): $(ALL_OBJS)
	$(AR) rcs $@ $(ALL_OBJS)

# Sampling top-64 kernel + CPU sampler. Needs a GPU but no model: exits non-zero on a wrong
# candidate, a broken seed, or a kernel over its time budget.
TEST_FRAMEWORKS := -framework Metal -framework Foundation -framework IOSurface \
                   -framework CoreFoundation -framework Accelerate

$(BUILD_DIR)/test_topk: tests/test_topk.mm $(SRC_DIR)/qwen4_engine.mm $(INC_DIR)/*.h $(SRC_DIR)/*.hpp \
                        $(KERNEL_DIR)/qwen4_abi.h $(BUILD_DIR)/gguf_loader.o $(BUILD_DIR)/ane_prefill.o
	$(CXX) $(CXXFLAGS) -Wno-unused-function $< $(BUILD_DIR)/gguf_loader.o $(BUILD_DIR)/ane_prefill.o \
		$(TEST_FRAMEWORKS) -o $@

test-topk: $(BUILD_DIR)/test_topk $(METALLIB_OUT)
	$(BUILD_DIR)/test_topk $(METALLIB_OUT)

# Idle-residency contract on the real GPU, without the model.
test-residency: $(BUILD_DIR)/test_idle_residency
	$(BUILD_DIR)/test_idle_residency $(BUILD_DIR)

$(BUILD_DIR)/test_decode_kernels: tests/test_decode_kernels.mm $(KERNEL_DIR)/qwen4_abi.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -framework Metal -framework Foundation -o $@

test-decode: $(BUILD_DIR)/test_decode_kernels $(METALLIB_OUT)
	$(BUILD_DIR)/test_decode_kernels $(METALLIB_OUT)

$(BUILD_DIR)/test_draft_kernels: tests/test_draft_kernels.mm $(KERNEL_DIR)/qwen4_abi.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -framework Metal -framework Foundation -o $@

test-draft: $(BUILD_DIR)/test_draft_kernels $(METALLIB_OUT)
	$(BUILD_DIR)/test_draft_kernels $(METALLIB_OUT)

$(BUILD_DIR)/test_rows_kernels: tests/test_rows_kernels.mm $(KERNEL_DIR)/qwen4_abi.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -framework Metal -framework Foundation -o $@

test-rows: $(BUILD_DIR)/test_rows_kernels $(METALLIB_OUT)
	$(BUILD_DIR)/test_rows_kernels $(METALLIB_OUT)

$(BUILD_DIR)/test_idle_residency: tests/test_idle_residency.mm $(BUILD_DIR)/gguf_loader.o
	$(CXX) $(CXXFLAGS) $^ -framework Metal -framework Foundation -framework Accelerate -o $@

$(BUILD_DIR)/test_expert_cache: tests/test_expert_cache.cpp $(SRC_DIR)/expert_cache.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

test-expert-cache: $(BUILD_DIR)/test_expert_cache
	$(BUILD_DIR)/test_expert_cache

$(BUILD_DIR)/test_inkling_kernels: tests/test_inkling_kernels.mm $(KERNEL_DIR)/inkling_abi.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -framework Metal -framework Foundation -o $@

# Times alternative kernels without a model: bench_inkling_kernels qwen4.metallib [rounds] [filter]
$(BUILD_DIR)/bench_inkling_kernels: tests/bench_inkling_kernels.mm $(KERNEL_DIR)/inkling_abi.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -framework Metal -framework Foundation -o $@

$(BUILD_DIR)/test_inkling_draft_kernels: tests/test_inkling_draft_kernels.mm $(KERNEL_DIR)/inkling_abi.h $(KERNEL_DIR)/inkling_draft_abi.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -framework Metal -framework Foundation -o $@

test-inkling: $(BUILD_DIR)/test_inkling_kernels $(BUILD_DIR)/test_inkling_draft_kernels $(METALLIB_OUT)
	$(BUILD_DIR)/test_inkling_kernels $(METALLIB_OUT)
	$(BUILD_DIR)/test_inkling_draft_kernels $(METALLIB_OUT)

# These need the model, see the files.
$(BUILD_DIR)/test_draft_bench: tests/test_draft_bench.mm $(LIB_OUT)
	$(CXX) $(CXXFLAGS) $< $(LIB_OUT) $(TEST_FRAMEWORKS) -o $@

$(BUILD_DIR)/bench_rows: tests/bench_rows.mm $(SRC_DIR)/qwen4_engine.mm $(INC_DIR)/*.h $(SRC_DIR)/*.hpp \
                         $(KERNEL_DIR)/qwen4_abi.h $(BUILD_DIR)/gguf_loader.o $(BUILD_DIR)/ane_prefill.o
	$(CXX) $(CXXFLAGS) -Wno-unused-function $< $(BUILD_DIR)/gguf_loader.o $(BUILD_DIR)/ane_prefill.o \
		$(TEST_FRAMEWORKS) -o $@

$(BUILD_DIR)/test_inkling_%: tests/test_inkling_%.mm $(LIB_OUT)
	$(CXX) $(CXXFLAGS) $< $(LIB_OUT) $(TEST_FRAMEWORKS) -o $@

$(BUILD_DIR)/tune_inkling: tests/tune_inkling.mm $(LIB_OUT)
	$(CXX) $(CXXFLAGS) $< $(LIB_OUT) $(TEST_FRAMEWORKS) -o $@

clean:
	rm -rf $(BUILD_DIR)/*.air $(BUILD_DIR)/*.o $(METALLIB_OUT) $(LIB_OUT) $(BUILD_DIR)/test_topk
