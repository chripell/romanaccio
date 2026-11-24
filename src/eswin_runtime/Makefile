# Makefile for Open ESWIN NPU Runtime (eswin_runtime)

CROSS_COMPILE ?= 
CXX            = $(CROSS_COMPILE)g++
CC             = $(CROSS_COMPILE)gcc

CXXFLAGS      += -std=c++17 -O3 -fopenmp -Wall -Wextra -fPIC -pthread -Iinclude
LDFLAGS       += -fopenmp -ldl -pthread

# Layer 0' (Milestone 11): build the direct kernel ioctl backend into the library.
# make ENABLE_DIRECT_KERNEL_MODE=1
ENABLE_DIRECT_KERNEL_MODE ?= 0
ifeq ($(ENABLE_DIRECT_KERNEL_MODE),1)
CXXFLAGS      += -DES_ENABLE_DIRECT_KERNEL_MODE=1
endif

BUILD_DIR      = build
SRC_DIR        = src
TEST_DIR       = tests

SRCS           = $(SRC_DIR)/backend/driver_wrapper.cpp \
                 $(SRC_DIR)/backend/dsp_driver.cpp \
                 $(SRC_DIR)/backend/dma_buffer.cpp \
                 $(SRC_DIR)/backend/worker_pool.cpp \
                 $(SRC_DIR)/backend/pipeline_executor.cpp \
                 $(SRC_DIR)/backend/direct_kernel_backend.cpp \
                 $(SRC_DIR)/model/sha256.cpp \
                 $(SRC_DIR)/model/model_manifest.cpp \
                 $(SRC_DIR)/model/embedding_table.cpp \
                 $(SRC_DIR)/model/safetensors_loader.cpp \
                 $(SRC_DIR)/model/downloader.cpp \
                 $(SRC_DIR)/nlp/sampler.cpp \
                 $(SRC_DIR)/nlp/tokenizer.cpp \
                 $(SRC_DIR)/llm/kv_cache.cpp \
                 $(SRC_DIR)/llm/hardware_kv_cache.cpp \
                 $(SRC_DIR)/llm/moe_router.cpp \
                 $(SRC_DIR)/llm/transformer_session.cpp \
                 $(SRC_DIR)/api/es_runtime.cpp

OBJS           = $(patsubst %.cpp, $(BUILD_DIR)/%.o, $(SRCS))
TARGET_LIB     = $(BUILD_DIR)/libes_runtime.so
TEST_DMA       = $(BUILD_DIR)/test_dma_alloc
TEST_CONCUR    = $(BUILD_DIR)/test_dual_die_concurrency
TEST_MANIFEST  = $(BUILD_DIR)/test_manifest
TEST_NLP       = $(BUILD_DIR)/test_tokenizer_sampler
TEST_SESSION   = $(BUILD_DIR)/test_transformer_session
TEST_E2E       = $(BUILD_DIR)/test_runtime_e2e
TEST_CHAIN     = $(BUILD_DIR)/test_layer_chaining
TEST_EMBED     = $(BUILD_DIR)/test_embedding_loader
TEST_KVHW      = $(BUILD_DIR)/test_hardware_kv_cache
TEST_E2E_DS    = $(BUILD_DIR)/test_deepseek_e2e
TEST_DKMODE    = $(BUILD_DIR)/test_direct_kernel_mode
TEST_MOE       = $(BUILD_DIR)/test_moe_router
TEST_SLICE     = $(BUILD_DIR)/test_buffer_slice
TEST_PCACHE    = $(BUILD_DIR)/test_prefix_cache
TOOL_FETCH     = $(BUILD_DIR)/eswin-fetch
TOOL_CHAT      = $(BUILD_DIR)/eswin-chat
TOOL_VISION    = $(BUILD_DIR)/vision_session
TOOL_HEADCHK   = $(BUILD_DIR)/vision_head_check
TOOL_HW01V     = $(BUILD_DIR)/stress_hw01_vision

.PHONY: all test clean

all: $(TARGET_LIB) $(TEST_DMA) $(TEST_CONCUR) $(TEST_MANIFEST) $(TEST_NLP) $(TEST_SESSION) $(TEST_E2E) $(TEST_CHAIN) $(TEST_EMBED) $(TEST_KVHW) $(TEST_E2E_DS) $(TEST_DKMODE) $(TEST_MOE) $(TEST_SLICE) $(TEST_PCACHE) $(TOOL_FETCH) $(TOOL_CHAT)

$(BUILD_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TARGET_LIB): $(OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) -shared -o $@ $^ $(LDFLAGS)
	@echo "Built: $@"

$(TEST_DMA): $(TEST_DIR)/test_dma_alloc.cpp $(OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@ $(LDFLAGS)
	@echo "Built: $@"

$(TEST_CONCUR): $(TEST_DIR)/test_dual_die_concurrency.cpp $(OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@ $(LDFLAGS)
	@echo "Built: $@"

$(TEST_MANIFEST): $(TEST_DIR)/test_manifest.cpp $(OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@ $(LDFLAGS)
	@echo "Built: $@"

$(TOOL_FETCH): tools/eswin_fetch.cpp $(OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@ $(LDFLAGS)
	@echo "Built: $@"

$(TOOL_CHAT): tools/eswin_chat.cpp $(OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@ $(LDFLAGS)
	@echo "Built: $@"

$(TOOL_VISION): tools/vision_session.cpp src/vision/detect_head.cpp $(OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tools/vision_session.cpp src/vision/detect_head.cpp $(OBJS) -o $@ $(LDFLAGS)
	@echo "Built: $@"

$(TOOL_HEADCHK): tools/vision_head_check.cpp src/vision/detect_head.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tools/vision_head_check.cpp src/vision/detect_head.cpp -o $@ $(LDFLAGS)
	@echo "Built: $@"

$(TOOL_HW01V): tools/stress_hw01_vision.cpp $(OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@ $(LDFLAGS)
	@echo "Built: $@"

# Host rescale+SiLU pricing for the split-rescale head design (FINDINGS §72). No runtime deps.
$(BUILD_DIR)/bench_host_act: tools/bench_host_act.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "Built: $@"

$(TEST_NLP): $(TEST_DIR)/test_tokenizer_sampler.cpp $(OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@ $(LDFLAGS)
	@echo "Built: $@"

$(TEST_SESSION): $(TEST_DIR)/test_transformer_session.cpp $(OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@ $(LDFLAGS)
	@echo "Built: $@"

$(TEST_E2E): $(TEST_DIR)/test_runtime_e2e.cpp $(OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@ $(LDFLAGS)
	@echo "Built: $@"

$(TEST_CHAIN): $(TEST_DIR)/test_layer_chaining.cpp $(OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@ $(LDFLAGS)
	@echo "Built: $@"

$(TEST_EMBED): $(TEST_DIR)/test_embedding_loader.cpp $(OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@ $(LDFLAGS)
	@echo "Built: $@"

$(TEST_KVHW): $(TEST_DIR)/test_hardware_kv_cache.cpp $(OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@ $(LDFLAGS)
	@echo "Built: $@"

$(TEST_E2E_DS): $(TEST_DIR)/test_deepseek_e2e.cpp $(OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@ $(LDFLAGS)
	@echo "Built: $@"

$(TEST_DKMODE): $(TEST_DIR)/test_direct_kernel_mode.cpp $(OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@ $(LDFLAGS)
	@echo "Built: $@"

$(TEST_MOE): $(TEST_DIR)/test_moe_router.cpp $(OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@ $(LDFLAGS)
	@echo "Built: $@"

$(TEST_SLICE): $(TEST_DIR)/test_buffer_slice.cpp $(OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@ $(LDFLAGS)
	@echo "Built: $@"

$(TEST_PCACHE): $(TEST_DIR)/test_prefix_cache.cpp include/prefix_cache.hpp $(OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@ $(LDFLAGS)
	@echo "Built: $@"

test: $(TEST_DMA) $(TEST_CONCUR) $(TEST_MANIFEST) $(TEST_NLP) $(TEST_SESSION) $(TEST_E2E) $(TEST_CHAIN) $(TEST_EMBED) $(TEST_KVHW) $(TEST_E2E_DS) $(TEST_DKMODE) $(TEST_MOE) $(TEST_SLICE) $(TEST_PCACHE)
	@echo "Running Milestone 1 DMA test suite..."
	@LD_LIBRARY_PATH=$(BUILD_DIR):/lib:/usr/lib:$$LD_LIBRARY_PATH $(TEST_DMA)
	@echo "\nRunning Milestone 2 Dual-Die Concurrency test suite..."
	@LD_LIBRARY_PATH=$(BUILD_DIR):/lib:/usr/lib:$$LD_LIBRARY_PATH $(TEST_CONCUR) 20
	@echo "\nRunning Milestone 3 Model Package Manifest test suite..."
	@LD_LIBRARY_PATH=$(BUILD_DIR):/lib:/usr/lib:$$LD_LIBRARY_PATH $(TEST_MANIFEST)
	@echo "\nRunning Milestone 4 Tokenizer & Sampler test suite..."
	@LD_LIBRARY_PATH=$(BUILD_DIR):/lib:/usr/lib:$$LD_LIBRARY_PATH $(TEST_NLP)
	@echo "\nRunning Milestone 5 LLM Session & KV-Cache test suite..."
	@LD_LIBRARY_PATH=$(BUILD_DIR):/lib:/usr/lib:$$LD_LIBRARY_PATH $(TEST_SESSION)
	@echo "\nRunning Milestone 6 End-to-End C11 Integration test suite..."
	@LD_LIBRARY_PATH=$(BUILD_DIR):/lib:/usr/lib:$$LD_LIBRARY_PATH $(TEST_E2E)
	@echo "\nRunning Milestone 7 Multi-Layer Block Chaining test suite..."
	@LD_LIBRARY_PATH=$(BUILD_DIR):/lib:/usr/lib:$$LD_LIBRARY_PATH $(TEST_CHAIN)
	@echo "\nRunning Milestone 8 Embedding & Weights Loader test suite..."
	@LD_LIBRARY_PATH=$(BUILD_DIR):/lib:/usr/lib:$$LD_LIBRARY_PATH $(TEST_EMBED)
	@echo "\nRunning Milestone 9 Hardware MMZ KV-Cache test suite..."
	@LD_LIBRARY_PATH=$(BUILD_DIR):/lib:/usr/lib:$$LD_LIBRARY_PATH $(TEST_KVHW)
	@echo "\nRunning Milestone 10 DeepSeek/Qwen2 End-to-End test suite..."
	@LD_LIBRARY_PATH=$(BUILD_DIR):/lib:/usr/lib:$$LD_LIBRARY_PATH $(TEST_E2E_DS)
	@echo "\nRunning Milestone 11 Direct Kernel Mode test suite..."
	@LD_LIBRARY_PATH=$(BUILD_DIR):/lib:/usr/lib:$$LD_LIBRARY_PATH $(TEST_DKMODE)
	@echo "\nRunning DeepSeek-V2-Lite Phase 2 MoE Router test suite..."
	@LD_LIBRARY_PATH=$(BUILD_DIR):/lib:/usr/lib:$$LD_LIBRARY_PATH $(TEST_MOE)
	@echo "\nRunning Milestone 13 BufferSlice marshalling test suite..."
	@LD_LIBRARY_PATH=$(BUILD_DIR):/lib:/usr/lib:$$LD_LIBRARY_PATH $(TEST_SLICE)
	@echo "\nRunning Milestone 17A Hybrid Prefix Cache test suite..."
	@LD_LIBRARY_PATH=$(BUILD_DIR):/lib:/usr/lib:$$LD_LIBRARY_PATH $(TEST_PCACHE)

clean:
	rm -rf $(BUILD_DIR)
