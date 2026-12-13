CXX := g++
VK_EXTRA_INC ?=
CXXFLAGS := -O3 -std=c++17 -fPIC -Wall -Wextra -Wno-missing-field-initializers -Wno-unused-parameter -Wno-unused-function -Iinclude -I/usr/include/spirv_cross $(VK_EXTRA_INC)
SHADERC_LIB ?= -lshaderc
LDFLAGS := -shared -Wl,--no-undefined -ldl -lspirv-cross-c-shared $(SHADERC_LIB) -lxcb -lxcb-shm -lX11 -lXext -lpthread
GLSLANG := glslangValidator

BUILD_DIR := build
TARGET := $(BUILD_DIR)/libvulkan_smrast.so
CALLLOG_LAYER := $(BUILD_DIR)/libVkLayer_SMRAST_calllog.so
CALLLOG_LAYER_JSON := $(BUILD_DIR)/VkLayer_SMRAST_calllog.json
VCLOCK_LIB := $(BUILD_DIR)/libsmrast_vclock.so
SHADERS := $(BUILD_DIR)/smrast_clear.comp.spv $(BUILD_DIR)/smrast_bin.comp.spv $(BUILD_DIR)/smrast_bin_bda.comp.spv $(BUILD_DIR)/smrast_prim_bin.comp.spv $(BUILD_DIR)/smrast_fine.comp.spv $(BUILD_DIR)/smrast_indirect_prep.comp.spv $(BUILD_DIR)/smrast_mdi_compact.comp.spv $(BUILD_DIR)/smrast_idx_scan.comp.spv $(BUILD_DIR)/smrast_depth_only.comp.spv $(BUILD_DIR)/smrast_blit.comp.spv $(BUILD_DIR)/smrast_hiz_update.comp.spv $(BUILD_DIR)/smrast_xfb.comp.spv $(BUILD_DIR)/smrast_tap_id.comp.spv $(BUILD_DIR)/smrast_tap_reduce.comp.spv $(BUILD_DIR)/smrast_qadd.comp.spv $(BUILD_DIR)/smrast_mesh_prep.comp.spv $(BUILD_DIR)/smrast_rt_leaf.comp.spv $(BUILD_DIR)/smrast_rt_morton.comp.spv $(BUILD_DIR)/smrast_rt_sort.comp.spv $(BUILD_DIR)/smrast_rt_lbvh.comp.spv $(BUILD_DIR)/smrast_rt_omm.comp.spv $(BUILD_DIR)/smrast_rt_ind.comp.spv
SRCS := src/smrast_icd.cpp src/smrast_descriptors.cpp src/smrast_pipelines.cpp src/smrast_batch.cpp src/smrast_cmdbuf.cpp src/smrast_cmdbuf_draw.cpp src/smrast_cmdbuf_sync.cpp src/smrast_config.cpp src/smrast_batch_plan.cpp src/smrast_caps_profile.cpp src/smrast_spirv_ir.cpp src/smrast_raster_engine.cpp src/spirv_lower.cpp src/spirv_lower_geom.cpp src/spirv_lower_frag.cpp src/smrast_wsi.cpp src/smrast_caps.cpp src/smrast_dispatch.cpp src/smrast_tap.cpp src/tap/visibility_provider.cpp src/tap/async_writer.cpp src/tap/output_pipeline.cpp src/smrast_calllog.cpp src/smrast_trace_opt.cpp src/smrast_rt.cpp src/smrast_hopper_ptx.cpp src/smrast_hopper_uber.cpp src/smrast_hopper_cluster.cpp src/smrast_hopper_v17.cpp src/smrast_hopper_stencil.cpp src/smrast_hopper_bin.cpp src/smrast_hopper_fine_v17.cpp
OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(SRCS))

all: icd tools bench

icd: $(TARGET) $(SHADERS)

tools: $(CALLLOG_LAYER) $(CALLLOG_LAYER_JSON) $(VCLOCK_LIB) $(BUILD_DIR)/smrast_replay $(BUILD_DIR)/smrast_trace_compile $(BUILD_DIR)/smrast_trace_graph $(BUILD_DIR)/smrast_index_forge $(BUILD_DIR)/smrast_smas02_bench

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.cpp include/smrast_internal.h include/smrast_icd_internal.h include/smrast_cmdbuf_internal.h include/smrast_flags.h include/smrast_config.h include/smrast_batch_plan.h include/smrast_caps.h include/smrast_dispatch.h include/smrast_spirv_defs.h include/smrast_spirv_ir.h include/smrast_spirv_lower_internal.h include/smrast_tap.h include/smrast_hopper_ptx.h include/smrast_rt.h include/smrast_calllog.h include/smrast_trace_compiler.h include/smrast/tap/visibility_provider.h include/smrast/tap/async_writer.h include/smrast/tap/output_pipeline.h | $(BUILD_DIR)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TARGET): $(OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJS) -o $@ $(LDFLAGS)

$(CALLLOG_LAYER): src/smrast_calllog_layer.cpp src/smrast_calllog.cpp src/smrast_trace_opt.cpp include/smrast_calllog.h include/smrast_seccmd.h include/smrast_trace_compiler.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -fPIC -DSMRAST_CALLLOG_STANDALONE_LAYER -Wall -Wextra -Wno-missing-field-initializers -Wno-unused-parameter -Wno-unused-function -Iinclude $(VK_EXTRA_INC) -shared src/smrast_calllog_layer.cpp src/smrast_calllog.cpp src/smrast_trace_opt.cpp -o $@ -ldl -lpthread

$(CALLLOG_LAYER_JSON): | $(BUILD_DIR)
	printf '{\n  "file_format_version": "1.0.0",\n  "layer": {\n    "name": "VK_LAYER_SMRAST_calllog",\n    "type": "GLOBAL",\n    "library_path": "./libVkLayer_SMRAST_calllog.so",\n    "api_version": "1.3.290",\n    "implementation_version": "4",\n    "description": "SmCallLog v4.0 Hardware+Software Agnostic Lossless Capture Layer"\n  }\n}\n' > $@

$(VCLOCK_LIB): src/smrast_vclock_audio.cpp src/smrast_vclock.map | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -fPIC -Wall -Wextra -Wno-missing-field-initializers -Wno-unused-parameter -shared -Wl,--version-script=src/smrast_vclock.map src/smrast_vclock_audio.cpp -o $@ -ldl -lpthread

$(BUILD_DIR)/smrast_replay: tools/smrast_replay.cpp src/smrast_replay_tap.cpp src/smrast_asset_index.cpp src/smrast_trace_opt.cpp src/smrast_spirv_ir.cpp src/smrast_config.cpp src/smrast_dispatch.cpp src/sync/sync_graph.cpp src/sync/runtime_scheduler.cpp src/trace/trace_scanner.cpp src/trace/wire_decoder.cpp src/tap/visibility_provider.cpp src/tap/async_writer.cpp src/tap/output_pipeline.cpp src/asset/smas02_reader.cpp src/replay/zstd_pool.cpp src/replay/image_io.cpp src/replay/vk_device_ctx.cpp src/replay/trace_verify.cpp include/smrast_calllog.h include/smrast_seccmd.h include/smrast_replay_tap.h include/smrast_asset_index.h include/smrast_trace_compiler.h include/smrast_spirv_ir.h include/smrast/sync/sync_graph.h include/smrast/sync/runtime_scheduler.h include/smrast/trace/trace_scanner.h include/smrast/trace/wire_decoder.h include/smrast/common/checked_math.h include/smrast/tap/visibility_provider.h include/smrast/tap/async_writer.h include/smrast/tap/output_pipeline.h include/smrast/asset/smas02_reader.h include/smrast/replay/zstd_pool.h include/smrast/replay/image_io.h include/smrast/replay/vk_device_ctx.h include/smrast/replay/trace_verify.h include/smrast/replay/resource_version.h include/smrast/replay/bda_relocator.h include/smrast/replay/image_layout_tracker.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -Iinclude $(VK_EXTRA_INC) tools/smrast_replay.cpp src/smrast_replay_tap.cpp src/smrast_asset_index.cpp src/smrast_trace_opt.cpp src/smrast_spirv_ir.cpp src/smrast_config.cpp src/smrast_dispatch.cpp src/sync/sync_graph.cpp src/sync/runtime_scheduler.cpp src/trace/trace_scanner.cpp src/trace/wire_decoder.cpp src/tap/visibility_provider.cpp src/tap/async_writer.cpp src/tap/output_pipeline.cpp src/asset/smas02_reader.cpp src/replay/zstd_pool.cpp src/replay/image_io.cpp src/replay/vk_device_ctx.cpp src/replay/trace_verify.cpp -o $@ -ldl -lpthread

OOZ_OBJS := $(BUILD_DIR)/ooz_kraken.o $(BUILD_DIR)/ooz_bitknit.o $(BUILD_DIR)/ooz_lzna.o

$(BUILD_DIR)/ooz_kraken.o: third_party/ooz/kraken_lib.cpp third_party/ooz/stdafx.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -msse4.2 -fpermissive -w -Ithird_party/ooz -c $< -o $@

$(BUILD_DIR)/ooz_bitknit.o: third_party/ooz/bitknit.cpp third_party/ooz/stdafx.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -msse4.2 -fpermissive -w -Ithird_party/ooz -c $< -o $@

$(BUILD_DIR)/ooz_lzna.o: third_party/ooz/lzna.cpp third_party/ooz/stdafx.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -msse4.2 -fpermissive -w -Ithird_party/ooz -c $< -o $@

$(BUILD_DIR)/smrast_index_forge: tools/smrast_index_forge.cpp src/smrast_asset_index.cpp include/smrast_asset_index.h third_party/ooz/ooz.h $(OOZ_OBJS) | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -Iinclude -Ithird_party/ooz tools/smrast_index_forge.cpp src/smrast_asset_index.cpp $(OOZ_OBJS) -o $@ -lpthread

$(BUILD_DIR)/smrast_trace_compile: tools/smrast_trace_compile.cpp src/smrast_trace_compiler.cpp src/smrast_trace_opt.cpp src/sync/sync_graph.cpp src/trace/trace_scanner.cpp src/trace/wire_decoder.cpp include/smrast_trace_compiler.h include/smrast_calllog.h include/smrast/sync/sync_graph.h include/smrast/trace/trace_scanner.h include/smrast/trace/wire_decoder.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -Iinclude $(VK_EXTRA_INC) tools/smrast_trace_compile.cpp src/smrast_trace_compiler.cpp src/smrast_trace_opt.cpp src/sync/sync_graph.cpp src/trace/trace_scanner.cpp src/trace/wire_decoder.cpp -o $@ -ldl -lpthread

$(BUILD_DIR)/smrast_trace_graph: tools/smrast_trace_graph.cpp src/sync/sync_graph.cpp src/trace/trace_scanner.cpp src/trace/wire_decoder.cpp src/smrast_trace_opt.cpp include/smrast/sync/sync_graph.h include/smrast/trace/trace_scanner.h include/smrast/trace/wire_decoder.h include/smrast_calllog.h include/smrast_trace_compiler.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -Iinclude $(VK_EXTRA_INC) tools/smrast_trace_graph.cpp src/sync/sync_graph.cpp src/trace/trace_scanner.cpp src/trace/wire_decoder.cpp src/smrast_trace_opt.cpp -o $@ -ldl -lpthread

$(BUILD_DIR)/smrast_smas02_bench: tools/smrast_smas02_bench.cpp src/asset/smas02_reader.cpp include/smrast/asset/smas02_reader.h include/smrast_asset_index.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Iinclude tools/smrast_smas02_bench.cpp src/asset/smas02_reader.cpp -o $@ -lpthread

$(BUILD_DIR)/smrast_bin_bda.comp.spv: shaders/smrast_bin.comp | $(BUILD_DIR)
	$(GLSLANG) --target-env vulkan1.3 -DSMRAST_USE_BDA=1 -V $< -o $@

$(BUILD_DIR)/%.comp.spv: shaders/%.comp | $(BUILD_DIR)
	$(GLSLANG) --target-env vulkan1.3 -V $< -o $@

bench: $(BUILD_DIR)/smrast_stress_bench $(BUILD_DIR)/test_vk13_game_features $(BUILD_DIR)/test_v04_features $(BUILD_DIR)/test_v05_features $(BUILD_DIR)/test_v06_features $(BUILD_DIR)/test_v07_features $(BUILD_DIR)/test_v08_features $(BUILD_DIR)/test_v09_features $(BUILD_DIR)/test_v10_features $(BUILD_DIR)/test_v11_features $(BUILD_DIR)/test_v12_features $(BUILD_DIR)/test_v13_features $(BUILD_DIR)/test_v14_features $(BUILD_DIR)/test_v14_correctness_and_portability $(BUILD_DIR)/test_v15_features $(BUILD_DIR)/test_v16_features $(BUILD_DIR)/test_hopper_cuda $(BUILD_DIR)/test_audit_hardening $(BUILD_DIR)/test_lossless_diff $(BUILD_DIR)/test_rt_sw $(BUILD_DIR)/test_dx12_perf $(BUILD_DIR)/test_bucket_a

$(BUILD_DIR)/test_bucket_a: bench/test_bucket_a.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers $(VK_EXTRA_INC) bench/test_bucket_a.cpp -o $@ -lvulkan -lm

$(BUILD_DIR)/test_dx12_perf: bench/test_dx12_perf.cpp bench/dx12_perf.vert bench/dx12_perf.frag bench/dx12_perf.comp | $(BUILD_DIR)
	$(GLSLANG) --target-env vulkan1.3 -V bench/dx12_perf.vert -o bench/dx12_perf.vert.spv
	$(GLSLANG) --target-env vulkan1.3 -V bench/dx12_perf.frag -o bench/dx12_perf.frag.spv
	$(GLSLANG) --target-env vulkan1.3 -V bench/dx12_perf.comp -o bench/dx12_perf.comp.spv
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers bench/test_dx12_perf.cpp -o $@ -lvulkan -lm

$(BUILD_DIR)/test_rt_sw: bench/test_rt_sw.cpp bench/rt_rayquery.comp | $(BUILD_DIR)
	$(GLSLANG) --target-env vulkan1.3 -V bench/rt_rayquery.comp -o bench/rt_rayquery.comp.spv
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers bench/test_rt_sw.cpp -o $@ -lvulkan -lm

$(BUILD_DIR)/test_lossless_diff: bench/test_lossless_diff.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra bench/test_lossless_diff.cpp -o $@ -lvulkan -lm

$(BUILD_DIR)/test_audit_hardening: bench/test_audit_hardening.cpp $(BUILD_DIR)/smrast_dispatch.o $(BUILD_DIR)/smrast_config.o include/smrast_dispatch.h include/smrast_config.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Iinclude bench/test_audit_hardening.cpp $(BUILD_DIR)/smrast_dispatch.o $(BUILD_DIR)/smrast_config.o -o $@ -lvulkan -lm

$(BUILD_DIR)/test_v16_features: bench/test_v16_features.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 bench/test_v16_features.cpp -o $@ -lvulkan -lm

$(BUILD_DIR)/test_hopper_cuda: bench/test_hopper_cuda.cpp bench/hopper_shadow.vert | $(BUILD_DIR)
	$(GLSLANG) -V bench/hopper_shadow.vert -o bench/hopper_shadow.vert.spv
	$(CXX) -O3 -std=c++17 bench/test_hopper_cuda.cpp -o $@ -lvulkan -ldl -lm

$(BUILD_DIR)/test_v15_features: bench/test_v15_features.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 bench/test_v15_features.cpp -o $@ -lvulkan -lm

$(BUILD_DIR)/test_v14_features: bench/test_v14_features.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 bench/test_v14_features.cpp -o $@ -lvulkan -lm

$(BUILD_DIR)/test_v14_correctness_and_portability: bench/test_v14_correctness_and_portability.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 bench/test_v14_correctness_and_portability.cpp -o $@ -lvulkan -lm

$(BUILD_DIR)/test_v13_features: bench/test_v13_features.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 bench/test_v13_features.cpp -o $@ -lvulkan -lm

$(BUILD_DIR)/test_v12_features: bench/test_v12_features.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 bench/test_v12_features.cpp -o $@ -lvulkan -lm

$(BUILD_DIR)/test_v11_features: bench/test_v11_features.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 bench/test_v11_features.cpp -o $@ -lvulkan -lm

$(BUILD_DIR)/test_v10_features: bench/test_v10_features.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 bench/test_v10_features.cpp -o $@ -lvulkan -lm -lpthread

$(BUILD_DIR)/test_v09_features: bench/test_v09_features.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 bench/test_v09_features.cpp -o $@ -lvulkan -lm

$(BUILD_DIR)/test_v04_features: bench/test_v04_features.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 bench/test_v04_features.cpp -o $@ -lvulkan -lm

$(BUILD_DIR)/test_v05_features: bench/test_v05_features.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 bench/test_v05_features.cpp -o $@ -lvulkan -lm

$(BUILD_DIR)/test_v06_features: bench/test_v06_features.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 bench/test_v06_features.cpp -o $@ -lvulkan -lm

$(BUILD_DIR)/test_v07_features: bench/test_v07_features.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 bench/test_v07_features.cpp -o $@ -lvulkan -lm

$(BUILD_DIR)/test_v08_features: bench/test_v08_features.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 bench/test_v08_features.cpp -o $@ -lvulkan -lm

$(BUILD_DIR)/smrast_stress_bench: bench/smrast_stress_bench.cpp bench/pbr.vert bench/pbr.frag | $(BUILD_DIR)
	$(GLSLANG) -V bench/pbr.vert -o bench/pbr.vert.spv
	$(GLSLANG) -V bench/pbr.frag -o bench/pbr.frag.spv
	$(CXX) -O3 -std=c++17 bench/smrast_stress_bench.cpp -o $@ -lvulkan -lm

$(BUILD_DIR)/test_vk13_game_features: bench/test_vk13_game_features.cpp bench/inst.vert bench/inst.frag bench/post.vert bench/post.frag | $(BUILD_DIR)
	$(GLSLANG) -V bench/inst.vert -o bench/inst.vert.spv
	$(GLSLANG) -V bench/inst.frag -o bench/inst.frag.spv
	$(GLSLANG) -V bench/post.vert -o bench/post.vert.spv
	$(GLSLANG) -V bench/post.frag -o bench/post.frag.spv
	$(CXX) -O3 -std=c++17 bench/test_vk13_game_features.cpp -o $@ -lvulkan -lm

UNIT_SRCS := tests/test_unit.cpp src/smrast_config.cpp src/smrast_batch_plan.cpp src/smrast_dispatch.cpp src/smrast_caps_profile.cpp src/smrast_spirv_ir.cpp src/smrast_trace_opt.cpp src/smrast_replay_tap.cpp src/smrast_asset_index.cpp src/sync/sync_graph.cpp src/sync/runtime_scheduler.cpp src/trace/trace_scanner.cpp src/trace/wire_decoder.cpp src/tap/visibility_provider.cpp src/tap/async_writer.cpp src/tap/output_pipeline.cpp src/asset/smas02_reader.cpp
UNIT_HDRS := include/smrast_flags.h include/smrast_config.h include/smrast_batch_plan.h include/smrast_dispatch.h include/smrast_caps.h include/smrast_spirv_defs.h include/smrast_spirv_ir.h include/smrast_trace_compiler.h include/smrast_replay_tap.h include/smrast_asset_index.h include/smrast/sync/sync_graph.h include/smrast/sync/runtime_scheduler.h include/smrast/trace/trace_scanner.h include/smrast/trace/wire_decoder.h include/smrast/common/checked_math.h include/smrast/tap/visibility_provider.h include/smrast/tap/async_writer.h include/smrast/tap/output_pipeline.h include/smrast/asset/smas02_reader.h include/smrast/replay/resource_version.h include/smrast/replay/bda_relocator.h include/smrast/replay/image_layout_tracker.h tests/doctest.h

$(BUILD_DIR)/test_unit: $(UNIT_SRCS) $(UNIT_HDRS) | $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -Wno-unused-const-variable -Iinclude -Itests $(UNIT_SRCS) -o $@ -ldl -lpthread

$(BUILD_DIR)/test_unit_asan: $(UNIT_SRCS) $(UNIT_HDRS) | $(BUILD_DIR)
	$(CXX) -O1 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -Wno-unused-const-variable -Iinclude -Itests $(UNIT_SRCS) -o $@ -ldl -lpthread

$(BUILD_DIR)/test_unit_tsan: $(UNIT_SRCS) $(UNIT_HDRS) | $(BUILD_DIR)
	$(CXX) -O1 -g -std=c++17 -fsanitize=thread -fno-omit-frame-pointer -Wall -Wextra -Werror -Wno-unused-const-variable -Iinclude -Itests $(UNIT_SRCS) -o $@ -ldl -lpthread

$(BUILD_DIR)/test_unit_noknobs: $(UNIT_SRCS) $(UNIT_HDRS) | $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -DSMRAST_ENABLE_INTERNAL_KNOBS=0 -Wall -Wextra -Werror -Wno-unused-const-variable -Iinclude -Itests $(UNIT_SRCS) -o $@ -ldl -lpthread

test-unit: $(BUILD_DIR)/test_unit
	./$(BUILD_DIR)/test_unit

test-unit-asan: $(BUILD_DIR)/test_unit_asan
	./$(BUILD_DIR)/test_unit_asan

test-unit-tsan: $(BUILD_DIR)/test_unit_tsan
	@if setarch $$(uname -m) -R true 2>/dev/null; then setarch $$(uname -m) -R ./$(BUILD_DIR)/test_unit_tsan; else ./$(BUILD_DIR)/test_unit_tsan; fi

test-unit-noknobs: $(BUILD_DIR)/test_unit_noknobs
	./$(BUILD_DIR)/test_unit_noknobs

FUZZ_SRCS := tests/fuzz_smcl_smas02.cpp src/sync/sync_graph.cpp src/trace/trace_scanner.cpp src/trace/wire_decoder.cpp src/asset/smas02_reader.cpp src/smrast_spirv_ir.cpp src/smrast_trace_opt.cpp src/smrast_config.cpp src/smrast_dispatch.cpp
$(BUILD_DIR)/fuzz_smcl_smas02_smoke: $(FUZZ_SRCS) | $(BUILD_DIR)
	$(CXX) -O1 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -Iinclude $(FUZZ_SRCS) -o $@ -ldl -lpthread

fuzz-smoke: $(BUILD_DIR)/fuzz_smcl_smas02_smoke
	ASAN_OPTIONS=detect_leaks=0 ./$(BUILD_DIR)/fuzz_smcl_smas02_smoke

DIRTY_DIFF_SRCS := tools/smrast_dirty_diff_test.cpp src/smrast_calllog.cpp src/smrast_trace_opt.cpp src/replay/zstd_pool.cpp src/trace/trace_scanner.cpp src/trace/wire_decoder.cpp src/sync/sync_graph.cpp
$(BUILD_DIR)/smrast_dirty_diff_test: $(DIRTY_DIFF_SRCS) include/smrast_calllog.h | $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -DSMRAST_CALLLOG_STANDALONE_LAYER -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -Iinclude $(DIRTY_DIFF_SRCS) -o $@ -ldl -lpthread

test-dirty-backends: $(BUILD_DIR)/smrast_dirty_diff_test
	./$(BUILD_DIR)/smrast_dirty_diff_test

FAULT_INJ_SRCS := tests/test_fault_injection.cpp src/smrast_config.cpp src/smrast_dispatch.cpp src/smrast_spirv_ir.cpp src/smrast_trace_opt.cpp src/smrast_replay_tap.cpp src/smrast_asset_index.cpp src/sync/sync_graph.cpp src/sync/runtime_scheduler.cpp src/trace/trace_scanner.cpp src/trace/wire_decoder.cpp src/tap/visibility_provider.cpp src/tap/async_writer.cpp src/tap/output_pipeline.cpp src/asset/smas02_reader.cpp
$(BUILD_DIR)/test_fault_injection: $(FAULT_INJ_SRCS) $(UNIT_HDRS) | $(BUILD_DIR)
	$(CXX) -O1 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -Wno-unused-const-variable -Iinclude -Itests $(FAULT_INJ_SRCS) -o $@ -ldl -lpthread

test-fault-injection: $(BUILD_DIR)/test_fault_injection
	ASAN_OPTIONS=detect_leaks=0 ./$(BUILD_DIR)/test_fault_injection

$(BUILD_DIR)/test_spirv_exec_diff: bench/test_spirv_exec_diff.cpp src/smrast_spirv_ir.cpp src/smrast_config.cpp src/smrast_dispatch.cpp include/smrast_spirv_ir.h | $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -Iinclude $(VK_EXTRA_INC) bench/test_spirv_exec_diff.cpp src/smrast_spirv_ir.cpp src/smrast_config.cpp src/smrast_dispatch.cpp -o $@ -lvulkan -ldl -lpthread -lm

test-spirv-exec-diff: $(BUILD_DIR)/test_spirv_exec_diff
	./$(BUILD_DIR)/test_spirv_exec_diff

$(BUILD_DIR)/test_hw_vs_sw_conformance: bench/test_hw_vs_sw_conformance.cpp src/replay/vk_device_ctx.cpp src/smrast_spirv_ir.cpp src/smrast_config.cpp src/smrast_dispatch.cpp include/smrast/replay/frame_driver.h include/smrast/replay/vk_device_ctx.h include/smrast_spirv_ir.h | $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -Iinclude $(VK_EXTRA_INC) bench/test_hw_vs_sw_conformance.cpp src/replay/vk_device_ctx.cpp src/smrast_spirv_ir.cpp src/smrast_config.cpp src/smrast_dispatch.cpp -o $@ -ldl -lpthread -lm

test-hw-vs-sw-conformance: $(BUILD_DIR)/test_hw_vs_sw_conformance $(TARGET) $(SHADERS)
	./$(BUILD_DIR)/test_hw_vs_sw_conformance

.PHONY: all icd tools bench test-unit test-unit-asan test-unit-tsan test-unit-noknobs fuzz-smoke test-dirty-backends test-fault-injection test-spirv-exec-diff clean

clean:
	rm -rf $(BUILD_DIR) bench/*.spv
