CXX := g++
AR := ar
VK_EXTRA_INC ?=
CXXFLAGS := -O3 -std=c++17 -fPIC -Wall -Wextra -Wno-missing-field-initializers -Wno-unused-parameter -Wno-unused-function -Iinclude -Ibuild -I/usr/include/spirv_cross $(VK_EXTRA_INC)
LIB_CXXFLAGS := -O3 -std=c++17 -fPIC -Wall -Wextra -Wno-missing-field-initializers -Wno-unused-parameter -Wno-unused-function -Iinclude -Ibuild $(VK_EXTRA_INC)
SHADERC_LIB ?= -lshaderc
LDFLAGS := -shared -Wl,--no-undefined -ldl -lspirv-cross-c-shared $(SHADERC_LIB) -lxcb -lxcb-shm -lX11 -lXext -lpthread
GLSLANG := glslangValidator
SPIRV_OPT := $(shell command -v spirv-opt 2>/dev/null)

BUILD_DIR := build
TARGET := $(BUILD_DIR)/libvulkan_smrast.so
CALLLOG_LAYER := $(BUILD_DIR)/libVkLayer_SMRAST_calllog.so
CALLLOG_LAYER_JSON := $(BUILD_DIR)/VkLayer_SMRAST_calllog.json
VCLOCK_LIB := $(BUILD_DIR)/libsmrast_vclock.so
SHADERS := $(BUILD_DIR)/smrast_clear.comp.spv $(BUILD_DIR)/smrast_clear_bda.comp.spv $(BUILD_DIR)/smrast_bda_copy.comp.spv $(BUILD_DIR)/smrast_bin.comp.spv $(BUILD_DIR)/smrast_bin_bda.comp.spv $(BUILD_DIR)/smrast_bin_striped.comp.spv $(BUILD_DIR)/smrast_bin_bda_striped.comp.spv $(BUILD_DIR)/smrast_prim_bin.comp.spv $(BUILD_DIR)/smrast_fine.comp.spv $(BUILD_DIR)/smrast_occ_fine.comp.spv $(BUILD_DIR)/smrast_indirect_prep.comp.spv $(BUILD_DIR)/smrast_mdi_compact.comp.spv $(BUILD_DIR)/smrast_idx_scan.comp.spv $(BUILD_DIR)/smrast_depth_only.comp.spv $(BUILD_DIR)/smrast_blit.comp.spv $(BUILD_DIR)/smrast_img_sync_2d.comp.spv $(BUILD_DIR)/smrast_img_sync_3d.comp.spv $(BUILD_DIR)/smrast_hiz_update.comp.spv $(BUILD_DIR)/smrast_xfb.comp.spv $(BUILD_DIR)/smrast_tap_id.comp.spv $(BUILD_DIR)/smrast_tap_reduce.comp.spv $(BUILD_DIR)/smrast_qadd.comp.spv $(BUILD_DIR)/smrast_mesh_prep.comp.spv $(BUILD_DIR)/smrast_rt_leaf.comp.spv $(BUILD_DIR)/smrast_rt_morton.comp.spv $(BUILD_DIR)/smrast_rt_sort.comp.spv $(BUILD_DIR)/smrast_rt_lbvh.comp.spv $(BUILD_DIR)/smrast_rt_omm.comp.spv $(BUILD_DIR)/smrast_rt_ind.comp.spv

# ============================================================================
# Section 5.6: 6 Layered Static Libraries (zero circular dependencies)
#   1. libsmrast_trace.a   — SMCL wire decoder, scanner, FrameIR, write coalescer
#   2. libsmrast_sync.a    — sync DAG, O(log K) hazard tracker, retirement queue
#   3. libsmrast_spirv.a   — pure SPIR-V parser, Asset-MRT pass, BDA taint pass
#   4. libsmrast_tap.a     — visibility provider, async transactional writer, SMAS02
#   5. libsmrast_capture.a — writewatch/UFFD/softdirty backends, encoder, state
#   6. libsmrast_replay.a  — replay engine, tap/taint drivers, SecCmd, C ABI v1
# ============================================================================
TRACE_SRCS   := src/trace/trace_scanner.cpp src/trace/wire_decoder.cpp src/trace/frame_ir.cpp src/smrast_trace_opt.cpp
SYNC_SRCS    := src/sync/sync_graph.cpp src/sync/runtime_scheduler.cpp src/sync/retirement_queue.cpp
SPIRV_SRCS   := src/spirv/parser.cpp src/spirv/parser_wave.cpp src/spirv/parser_analysis.cpp src/spirv/asset_mrt_pass.cpp src/spirv/taint_bda_pass.cpp src/spirv/glsl_rewriter.cpp src/smrast_config.cpp src/smrast_dispatch.cpp src/smrast_caps_profile.cpp
TAP_SRCS     := src/tap/visibility_provider.cpp src/tap/async_writer.cpp src/tap/output_pipeline.cpp src/tap/exr_writer.cpp src/smrast_replay_tap.cpp src/smrast_asset_index.cpp src/asset/smas02_reader.cpp src/asset/resolver_context.cpp
CAPTURE_SRCS := src/capture/dirty_backends.cpp src/capture/frame_encoder.cpp src/capture/calllog_state.cpp src/capture/calllog_resources.cpp src/capture/calllog_submit.cpp src/capture/skip_render.cpp
REPLAY_SRCS  := src/replay/zstd_pool.cpp src/replay/image_io.cpp src/replay/vk_device_ctx.cpp src/replay/trace_verify.cpp src/replay/checkpoint.cpp src/replay/snapshot.cpp src/replay/engine_snapshot.cpp src/replay/engine_init.cpp src/replay/engine_sync.cpp src/replay/engine_resources.cpp src/replay/engine_core.cpp src/replay/tap_driver.cpp src/replay/tap_capture.cpp src/replay/tap_passes.cpp src/replay/taint_driver.cpp src/replay/seccmd_recorder.cpp src/replay/seccmd_rec_render.cpp src/replay/seccmd_rec_sync_rt.cpp src/replay/exec_resources.cpp src/replay/exec_pipelines.cpp src/replay/exec_descriptors.cpp src/replay/exec_submit.cpp src/replay/stream_executor.cpp src/c_api.cpp

TRACE_OBJS   := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(TRACE_SRCS))
SYNC_OBJS    := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(SYNC_SRCS))
SPIRV_OBJS   := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(SPIRV_SRCS))
TAP_OBJS     := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(TAP_SRCS))
CAPTURE_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(CAPTURE_SRCS))
REPLAY_OBJS  := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(REPLAY_SRCS))

LIB_TRACE   := $(BUILD_DIR)/libsmrast_trace.a
LIB_SYNC    := $(BUILD_DIR)/libsmrast_sync.a
LIB_SPIRV   := $(BUILD_DIR)/libsmrast_spirv.a
LIB_TAP     := $(BUILD_DIR)/libsmrast_tap.a
LIB_CAPTURE := $(BUILD_DIR)/libsmrast_capture.a
LIB_REPLAY  := $(BUILD_DIR)/libsmrast_replay.a
LIBS        := $(LIB_TRACE) $(LIB_SYNC) $(LIB_SPIRV) $(LIB_TAP) $(LIB_CAPTURE) $(LIB_REPLAY)

ICD_SRCS := src/icd/ring_allocator.cpp src/icd/barrier_tracker.cpp src/smrast_icd.cpp src/icd/icd_instance.cpp src/icd/icd_device.cpp src/icd/icd_queue_submit.cpp src/icd/icd_memory_image.cpp src/icd/icd_wsi_seccmd.cpp src/icd/desc_bindless.cpp src/icd/desc_update.cpp src/icd/desc_buffer.cpp src/icd/pipe_layouts_modes.cpp src/icd/pipe_gfx_create.cpp src/icd/batch_bindless_wave.cpp src/icd/batch_wave_prep.cpp src/icd/batch_flush_single.cpp src/icd/batch_flush_core.cpp src/icd/batch_flush_nanite.cpp src/icd/batch_dispatch.cpp src/icd/cmdbuf_lifecycle.cpp src/icd/cmdbuf_queries_sync.cpp src/icd/cmdbuf_barriers_i2a.cpp src/icd/cmdbuf_renderpass.cpp src/icd/draw_core.cpp src/icd/draw_ubos.cpp src/icd/draw_batch_enqueue.cpp src/icd/draw_single.cpp src/icd/draw_cmds.cpp src/icd/sync_dispatch.cpp src/icd/sync_clear_state.cpp src/icd/sync_barriers.cpp src/smrast_batch_plan.cpp src/smrast_raster_engine.cpp src/spirv_lower.cpp src/spirv_lower_geom.cpp src/spirv/geom_lower_mesh.cpp src/spirv/geom_tessellator.cpp src/spirv_lower_frag.cpp src/spirv/frag_lower_header.cpp src/spirv/frag_lower_shade.cpp src/spirv/frag_lower_mode5_quad.cpp src/spirv/frag_lower_mode4.cpp src/spirv/frag_lower_opaque.cpp src/smrast_wsi.cpp src/smrast_caps.cpp src/smrast_tap.cpp src/smrast_rt.cpp src/smrast_rt_rq.cpp src/smrast_rt_pipeline.cpp src/smrast_hopper_ptx.cpp src/smrast_hopper_uber.cpp src/smrast_hopper_cluster.cpp src/smrast_hopper_v17.cpp src/smrast_hopper_stencil.cpp src/smrast_hopper_bin.cpp src/smrast_hopper_fine_v17.cpp
ICD_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(ICD_SRCS))

all: libs icd tools bench

libs: $(LIBS)

icd: $(TARGET) $(SHADERS)

tools: $(CALLLOG_LAYER) $(CALLLOG_LAYER_JSON) $(VCLOCK_LIB) $(BUILD_DIR)/smrast_replay $(BUILD_DIR)/smrast_trace_compile $(BUILD_DIR)/smrast_compile_verify $(BUILD_DIR)/smrast_trace_graph $(BUILD_DIR)/smrast_index_forge $(BUILD_DIR)/smrast_smas02_bench

ABI_SHA_SRCS := $(sort $(filter-out shaders/smrast_scatter_copy.comp, $(wildcard src/spirv_lower*.cpp src/spirv/*.cpp include/smrast_spirv*.h include/smrast/spirv/*.h shaders/*.comp)))
ABI_SHA_HDR := $(BUILD_DIR)/smrast_abi_sha.h

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(ABI_SHA_HDR): $(ABI_SHA_SRCS) | $(BUILD_DIR)
	@h=$$(LC_ALL=C cat $(ABI_SHA_SRCS) | sha256sum | cut -c1-16); \
	printf '#pragma once\n#define SMRAST_COMPILER_ABI_SRC_SHA "%s"\n' "$$h" > $@.tmp; \
	cmp -s $@.tmp $@ || mv $@.tmp $@; \
	rm -f $@.tmp

$(BUILD_DIR)/spirv_lower.o $(BUILD_DIR)/icd/pipe_layouts_modes.o $(BUILD_DIR)/smrast_hopper_ptx.o $(BUILD_DIR)/replay/engine_init.o: $(ABI_SHA_HDR)

$(BUILD_DIR)/%.o: src/%.cpp | $(BUILD_DIR) $(ABI_SHA_HDR)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

-include $(wildcard $(BUILD_DIR)/*.d $(BUILD_DIR)/*/*.d)

$(LIB_TRACE): $(TRACE_OBJS) | $(BUILD_DIR)
	$(AR) rcs $@ $(TRACE_OBJS)

$(LIB_SYNC): $(SYNC_OBJS) | $(BUILD_DIR)
	$(AR) rcs $@ $(SYNC_OBJS)

$(LIB_SPIRV): $(SPIRV_OBJS) | $(BUILD_DIR)
	$(AR) rcs $@ $(SPIRV_OBJS)

$(LIB_TAP): $(TAP_OBJS) | $(BUILD_DIR)
	$(AR) rcs $@ $(TAP_OBJS)

$(LIB_CAPTURE): $(CAPTURE_OBJS) | $(BUILD_DIR)
	$(AR) rcs $@ $(CAPTURE_OBJS)

$(LIB_REPLAY): $(REPLAY_OBJS) | $(BUILD_DIR)
	$(AR) rcs $@ $(REPLAY_OBJS)

$(TARGET): $(ICD_OBJS) $(LIB_SPIRV) $(LIB_TAP) $(LIB_CAPTURE) $(LIB_TRACE) | $(BUILD_DIR)
	$(CXX) $(ICD_OBJS) $(LIB_CAPTURE) $(LIB_TAP) $(LIB_SPIRV) $(LIB_TRACE) -o $@ $(LDFLAGS)

CALLLOG_LAYER_SRCS := src/smrast_calllog_layer.cpp src/capture/layer_state.cpp src/capture/layer_device.cpp src/capture/layer_wsi.cpp src/capture/layer_sync.cpp src/capture/layer_cmd.cpp src/capture/mid_session_tracker.cpp
$(CALLLOG_LAYER): $(CALLLOG_LAYER_SRCS) src/capture/layer_internal.h src/capture/skip_render.h include/smrast/capture/mid_session_snapshot.h $(BUILD_DIR)/smrast_snap_msaa_spv.h $(BUILD_DIR)/replay/snapshot.o $(BUILD_DIR)/replay/zstd_pool.o $(BUILD_DIR)/smrast_asset_index.o $(LIB_CAPTURE) $(LIB_TRACE) include/smrast_calllog.h include/smrast_seccmd.h include/smrast_trace_compiler.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -fPIC -Wall -Wextra -Wno-missing-field-initializers -Wno-unused-parameter -Wno-unused-function -Iinclude -Isrc -Ibuild $(VK_EXTRA_INC) -shared -Wl,--no-undefined $(CALLLOG_LAYER_SRCS) $(BUILD_DIR)/replay/snapshot.o $(BUILD_DIR)/replay/zstd_pool.o $(BUILD_DIR)/smrast_asset_index.o $(LIB_CAPTURE) $(LIB_TRACE) -o $@ -ldl -lpthread

$(CALLLOG_LAYER_JSON): | $(BUILD_DIR)
	printf '{\n  "file_format_version": "1.0.0",\n  "layer": {\n    "name": "VK_LAYER_SMRAST_calllog",\n    "type": "GLOBAL",\n    "library_path": "./libVkLayer_SMRAST_calllog.so",\n    "api_version": "1.3.290",\n    "implementation_version": "4",\n    "description": "SmCallLog v4.0 Hardware+Software Agnostic Lossless Capture Layer"\n  }\n}\n' > $@

$(VCLOCK_LIB): src/smrast_vclock_audio.cpp src/smrast_vclock.map include/smrast/capture/vclock_core.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -fPIC -Wall -Wextra -Werror -Wno-missing-field-initializers -Wno-unused-parameter -Iinclude -shared -Wl,--version-script=src/smrast_vclock.map src/smrast_vclock_audio.cpp -o $@ -ldl -lpthread

$(BUILD_DIR)/smrast_replay: tools/smrast_replay.cpp $(ABI_SHA_HDR) $(LIB_REPLAY) $(LIB_TAP) $(LIB_SPIRV) $(LIB_SYNC) $(LIB_TRACE) | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -Iinclude -Ibuild $(VK_EXTRA_INC) tools/smrast_replay.cpp $(LIB_REPLAY) $(LIB_TAP) $(LIB_SPIRV) $(LIB_SYNC) $(LIB_TRACE) -o $@ -ldl -lpthread

OOZ_OBJS := $(BUILD_DIR)/ooz_kraken.o $(BUILD_DIR)/ooz_bitknit.o $(BUILD_DIR)/ooz_lzna.o

$(BUILD_DIR)/ooz_kraken.o: third_party/ooz/kraken_lib.cpp third_party/ooz/stdafx.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -msse4.2 -fpermissive -w -Ithird_party/ooz -c $< -o $@

$(BUILD_DIR)/ooz_bitknit.o: third_party/ooz/bitknit.cpp third_party/ooz/stdafx.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -msse4.2 -fpermissive -w -Ithird_party/ooz -c $< -o $@

$(BUILD_DIR)/ooz_lzna.o: third_party/ooz/lzna.cpp third_party/ooz/stdafx.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -msse4.2 -fpermissive -w -Ithird_party/ooz -c $< -o $@

$(BUILD_DIR)/smrast_index_forge: tools/smrast_index_forge.cpp $(LIB_TAP) include/smrast_asset_index.h third_party/ooz/ooz.h $(OOZ_OBJS) | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -Iinclude -Ithird_party/ooz tools/smrast_index_forge.cpp $(LIB_TAP) $(OOZ_OBJS) -o $@ -ldl -lpthread

$(BUILD_DIR)/smrast_trace_compile: tools/smrast_trace_compile.cpp src/smrast_trace_compiler.cpp $(BUILD_DIR)/replay/snapshot.o $(BUILD_DIR)/replay/zstd_pool.o $(BUILD_DIR)/smrast_asset_index.o $(LIB_SYNC) $(LIB_TRACE) include/smrast_trace_compiler.h include/smrast_calllog.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -Iinclude $(VK_EXTRA_INC) tools/smrast_trace_compile.cpp src/smrast_trace_compiler.cpp $(BUILD_DIR)/replay/snapshot.o $(BUILD_DIR)/replay/zstd_pool.o $(BUILD_DIR)/smrast_asset_index.o $(LIB_SYNC) $(LIB_TRACE) -o $@ -ldl -lpthread

$(BUILD_DIR)/smrast_compile_verify: tools/smrast_compile_verify.cpp src/smrast_trace_compiler.cpp $(LIB_REPLAY) $(LIB_TAP) $(LIB_SPIRV) $(LIB_SYNC) $(LIB_TRACE) include/smrast_trace_compiler.h include/smrast_calllog.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -Iinclude $(VK_EXTRA_INC) tools/smrast_compile_verify.cpp src/smrast_trace_compiler.cpp $(LIB_REPLAY) $(LIB_TAP) $(LIB_SPIRV) $(LIB_SYNC) $(LIB_TRACE) -o $@ -ldl -lpthread

$(BUILD_DIR)/smrast_trace_graph: tools/smrast_trace_graph.cpp $(LIB_SYNC) $(LIB_TRACE) include/smrast_calllog.h include/smrast_trace_compiler.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -Iinclude $(VK_EXTRA_INC) tools/smrast_trace_graph.cpp $(LIB_SYNC) $(LIB_TRACE) -o $@ -ldl -lpthread

$(BUILD_DIR)/smrast_smas02_bench: tools/smrast_smas02_bench.cpp $(LIB_TAP) include/smrast/asset/smas02_reader.h include/smrast_asset_index.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Iinclude tools/smrast_smas02_bench.cpp $(LIB_TAP) -o $@ -ldl -lpthread

$(BUILD_DIR)/smrast_bin_bda.comp.spv: shaders/smrast_bin.comp | $(BUILD_DIR)
	$(GLSLANG) --target-env vulkan1.3 -DSMRAST_USE_BDA=1 -V $< -o $@

$(BUILD_DIR)/smrast_bin.comp.spv: shaders/smrast_bin.comp | $(BUILD_DIR)
	$(GLSLANG) --target-env vulkan1.3 -V $< -o $@

$(BUILD_DIR)/smrast_bin_striped.comp.spv: shaders/smrast_bin.comp | $(BUILD_DIR)
	$(GLSLANG) --target-env vulkan1.3 -DSMRAST_BIN_STRIPED=1 -V $< -o $@

$(BUILD_DIR)/smrast_bin_bda_striped.comp.spv: shaders/smrast_bin.comp | $(BUILD_DIR)
	$(GLSLANG) --target-env vulkan1.3 -DSMRAST_USE_BDA=1 -DSMRAST_BIN_STRIPED=1 -V $< -o $@

$(BUILD_DIR)/smrast_occ_fine.comp.spv: shaders/smrast_occ_fine.comp | $(BUILD_DIR)
	$(GLSLANG) --target-env vulkan1.3 -V $< -o $@

$(BUILD_DIR)/smrast_scatter_copy_spv.h: shaders/smrast_scatter_copy.comp | $(BUILD_DIR)
	$(GLSLANG) --target-env vulkan1.2 -V --vn kSmRastScatterCopySpv $< -o $@

$(BUILD_DIR)/replay/engine_sync.o: $(BUILD_DIR)/smrast_scatter_copy_spv.h

SNAP_MSAA_SHADERS := \
	shaders/snapshot/snap_fs_tri.vert \
	shaders/snapshot/snap_msaa_to_1x_color_f.frag \
	shaders/snapshot/snap_msaa_to_1x_color_u.frag \
	shaders/snapshot/snap_msaa_to_1x_color_i.frag \
	shaders/snapshot/snap_msaa_to_1x_depth.frag \
	shaders/snapshot/snap_1x_to_msaa_color_f.frag \
	shaders/snapshot/snap_1x_to_msaa_color_u.frag \
	shaders/snapshot/snap_1x_to_msaa_color_i.frag \
	shaders/snapshot/snap_1x_to_msaa_depth.frag \
	shaders/snapshot/snap_1x_to_msaa_stencil.frag

$(BUILD_DIR)/smrast_snap_msaa_spv.h: $(SNAP_MSAA_SHADERS) | $(BUILD_DIR)
	@rm -f $@.tmp
	@printf '#pragma once\n#include <cstdint>\n' > $@.tmp
	@$(GLSLANG) --target-env vulkan1.2 -V --vn kSnapFsTriVert shaders/snapshot/snap_fs_tri.vert -o $@.part && cat $@.part >> $@.tmp
	@$(GLSLANG) --target-env vulkan1.2 -V --vn kSnapMsaaTo1xColorF shaders/snapshot/snap_msaa_to_1x_color_f.frag -o $@.part && cat $@.part >> $@.tmp
	@$(GLSLANG) --target-env vulkan1.2 -V --vn kSnapMsaaTo1xColorU shaders/snapshot/snap_msaa_to_1x_color_u.frag -o $@.part && cat $@.part >> $@.tmp
	@$(GLSLANG) --target-env vulkan1.2 -V --vn kSnapMsaaTo1xColorI shaders/snapshot/snap_msaa_to_1x_color_i.frag -o $@.part && cat $@.part >> $@.tmp
	@$(GLSLANG) --target-env vulkan1.2 -V --vn kSnapMsaaTo1xDepth shaders/snapshot/snap_msaa_to_1x_depth.frag -o $@.part && cat $@.part >> $@.tmp
	@$(GLSLANG) --target-env vulkan1.2 -V --vn kSnap1xToMsaaColorF shaders/snapshot/snap_1x_to_msaa_color_f.frag -o $@.part && cat $@.part >> $@.tmp
	@$(GLSLANG) --target-env vulkan1.2 -V --vn kSnap1xToMsaaColorU shaders/snapshot/snap_1x_to_msaa_color_u.frag -o $@.part && cat $@.part >> $@.tmp
	@$(GLSLANG) --target-env vulkan1.2 -V --vn kSnap1xToMsaaColorI shaders/snapshot/snap_1x_to_msaa_color_i.frag -o $@.part && cat $@.part >> $@.tmp
	@$(GLSLANG) --target-env vulkan1.2 -V --vn kSnap1xToMsaaDepth shaders/snapshot/snap_1x_to_msaa_depth.frag -o $@.part && cat $@.part >> $@.tmp
	@$(GLSLANG) --target-env vulkan1.2 -V --vn kSnap1xToMsaaStencil shaders/snapshot/snap_1x_to_msaa_stencil.frag -o $@.part && cat $@.part >> $@.tmp
	@rm -f $@.part
	@mv -f $@.tmp $@

$(BUILD_DIR)/replay/engine_snapshot.o: $(BUILD_DIR)/smrast_snap_msaa_spv.h

$(BUILD_DIR)/%.comp.spv: shaders/%.comp | $(BUILD_DIR)
	$(GLSLANG) --target-env vulkan1.3 -V $< -o $@
	@if [ -n "$(SPIRV_OPT)" ]; then $(SPIRV_OPT) -O $@ -o $@; fi

bench: $(BUILD_DIR)/smrast_stress_bench $(BUILD_DIR)/test_vk13_game_features $(BUILD_DIR)/test_v04_features $(BUILD_DIR)/test_v05_features $(BUILD_DIR)/test_v06_features $(BUILD_DIR)/test_v07_features $(BUILD_DIR)/test_v08_features $(BUILD_DIR)/test_v09_features $(BUILD_DIR)/test_v10_features $(BUILD_DIR)/test_v11_features $(BUILD_DIR)/test_v12_features $(BUILD_DIR)/test_v13_features $(BUILD_DIR)/test_v14_features $(BUILD_DIR)/test_v14_correctness_and_portability $(BUILD_DIR)/test_v15_features $(BUILD_DIR)/test_v16_features $(BUILD_DIR)/test_hopper_cuda $(BUILD_DIR)/test_audit_hardening $(BUILD_DIR)/test_lossless_diff $(BUILD_DIR)/test_rt_sw $(BUILD_DIR)/test_dx12_perf $(BUILD_DIR)/test_bucket_a $(BUILD_DIR)/test_hw_vs_sw_conformance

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

$(BUILD_DIR)/test_audit_hardening: bench/test_audit_hardening.cpp $(LIB_SPIRV) include/smrast_dispatch.h include/smrast_config.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Iinclude bench/test_audit_hardening.cpp $(LIB_SPIRV) -o $@ -lvulkan -lm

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

UNIT_SRCS := tests/test_unit.cpp src/icd/ring_allocator.cpp src/icd/barrier_tracker.cpp $(SPIRV_SRCS) src/smrast_batch_plan.cpp $(TRACE_SRCS) $(SYNC_SRCS) $(TAP_SRCS) $(CAPTURE_SRCS) src/capture/mid_session_tracker.cpp src/replay/checkpoint.cpp src/replay/snapshot.cpp src/replay/zstd_pool.cpp src/c_api.cpp
UNIT_HDRS := include/smrast/icd/ring_allocator.h include/smrast/icd/barrier_tracker.h include/smrast_flags.h include/smrast_config.h include/smrast_batch_plan.h include/smrast_dispatch.h include/smrast_caps.h include/smrast_spirv_defs.h include/smrast_spirv_ir.h include/smrast_trace_compiler.h include/smrast_replay_tap.h include/smrast_asset_index.h include/smrast/sync/sync_graph.h include/smrast/sync/runtime_scheduler.h include/smrast/sync/retirement_queue.h include/smrast/trace/trace_scanner.h include/smrast/trace/wire_decoder.h include/smrast/trace/frame_ir.h include/smrast/common/checked_math.h include/smrast/common/cache_key.h $(ABI_SHA_HDR) include/smrast/common/host_quota.h include/smrast/common/ts_interval.h include/smrast/tap/visibility_provider.h include/smrast/tap/async_writer.h include/smrast/tap/exr_writer.h include/smrast/tap/output_pipeline.h include/smrast/asset/smas02_reader.h include/smrast/replay/resource_version.h include/smrast/replay/bda_relocator.h include/smrast/replay/image_layout_tracker.h include/smrast/replay/snapshot.h include/smrast/replay/ds_rename.h include/smrast/replay/dump_frames.h include/smrast/replay/upload_merge.h include/smrast/replay/replay_vvl_helpers.h include/smrast/spirv/glsl_rewriter.h include/smrast/c_api.h include/smrast/capture/calllog_internal.h include/smrast/capture/vclock_core.h src/capture/skip_render.h tests/doctest.h

$(BUILD_DIR)/test_unit: $(UNIT_SRCS) $(UNIT_HDRS) | $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -Wno-missing-field-initializers -Wno-unused-const-variable -Wno-unused-parameter -Wno-unused-function -Iinclude -Isrc -Ibuild -Itests $(UNIT_SRCS) -o $@ -ldl -lpthread

$(BUILD_DIR)/test_unit_asan: $(UNIT_SRCS) $(UNIT_HDRS) | $(BUILD_DIR)
	$(CXX) -O1 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -Wno-missing-field-initializers -Wno-unused-const-variable -Wno-unused-parameter -Wno-unused-function -Iinclude -Isrc -Ibuild -Itests $(UNIT_SRCS) -o $@ -ldl -lpthread

$(BUILD_DIR)/test_unit_tsan: $(UNIT_SRCS) $(UNIT_HDRS) | $(BUILD_DIR)
	$(CXX) -O1 -g -std=c++17 -fsanitize=thread -fno-omit-frame-pointer -Wall -Wextra -Werror -Wno-missing-field-initializers -Wno-unused-const-variable -Wno-unused-parameter -Wno-unused-function -Iinclude -Isrc -Ibuild -Itests $(UNIT_SRCS) -o $@ -ldl -lpthread

$(BUILD_DIR)/test_unit_noknobs: $(UNIT_SRCS) $(UNIT_HDRS) | $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -DSMRAST_ENABLE_INTERNAL_KNOBS=0 -Wall -Wextra -Werror -Wno-missing-field-initializers -Wno-unused-const-variable -Wno-unused-parameter -Wno-unused-function -Iinclude -Isrc -Ibuild -Itests $(UNIT_SRCS) -o $@ -ldl -lpthread

test-env-manifest:
	python3 scripts/check_env_manifest.py

test-unit: $(BUILD_DIR)/test_unit
	./$(BUILD_DIR)/test_unit

test-unit-asan: $(BUILD_DIR)/test_unit_asan
	./$(BUILD_DIR)/test_unit_asan

test-unit-tsan: $(BUILD_DIR)/test_unit_tsan
	@if setarch $$(uname -m) -R true 2>/dev/null; then setarch $$(uname -m) -R ./$(BUILD_DIR)/test_unit_tsan; else ./$(BUILD_DIR)/test_unit_tsan; fi

test-unit-noknobs: $(BUILD_DIR)/test_unit_noknobs
	./$(BUILD_DIR)/test_unit_noknobs

FUZZ_SRCS := tests/fuzz_smcl_smas02.cpp $(SYNC_SRCS) $(TRACE_SRCS) $(SPIRV_SRCS) src/asset/smas02_reader.cpp
$(BUILD_DIR)/fuzz_smcl_smas02_smoke: $(FUZZ_SRCS) | $(BUILD_DIR)
	$(CXX) -O1 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -Iinclude -Ibuild $(FUZZ_SRCS) -o $@ -ldl -lpthread

fuzz-smoke: $(BUILD_DIR)/fuzz_smcl_smas02_smoke
	ASAN_OPTIONS=detect_leaks=0 ./$(BUILD_DIR)/fuzz_smcl_smas02_smoke

$(BUILD_DIR)/smrast_dirty_diff_test: tools/smrast_dirty_diff_test.cpp $(LIB_CAPTURE) $(LIB_REPLAY) $(LIB_SYNC) $(LIB_TRACE) include/smrast_calllog.h | $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -Iinclude -Ibuild tools/smrast_dirty_diff_test.cpp $(LIB_CAPTURE) $(LIB_REPLAY) $(LIB_TAP) $(LIB_SPIRV) $(LIB_SYNC) $(LIB_TRACE) -o $@ -ldl -lpthread

test-dirty-backends: $(BUILD_DIR)/smrast_dirty_diff_test
	./$(BUILD_DIR)/smrast_dirty_diff_test

FAULT_INJ_SRCS := tests/test_fault_injection.cpp $(SPIRV_SRCS) $(TRACE_SRCS) $(SYNC_SRCS) $(TAP_SRCS)
$(BUILD_DIR)/test_fault_injection: $(FAULT_INJ_SRCS) $(UNIT_HDRS) | $(BUILD_DIR)
	$(CXX) -O1 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -Wno-unused-const-variable -Iinclude -Ibuild -Itests $(FAULT_INJ_SRCS) -o $@ -ldl -lpthread

test-fault-injection: $(BUILD_DIR)/test_fault_injection
	ASAN_OPTIONS=detect_leaks=0 ./$(BUILD_DIR)/test_fault_injection

$(BUILD_DIR)/test_spirv_exec_diff: bench/test_spirv_exec_diff.cpp $(LIB_SPIRV) include/smrast_spirv_ir.h | $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -Iinclude $(VK_EXTRA_INC) bench/test_spirv_exec_diff.cpp $(LIB_SPIRV) -o $@ -lvulkan -ldl -lpthread -lm

test-spirv-exec-diff: $(BUILD_DIR)/test_spirv_exec_diff
	./$(BUILD_DIR)/test_spirv_exec_diff

$(BUILD_DIR)/test_hw_vs_sw_conformance: bench/test_hw_vs_sw_conformance.cpp $(LIB_REPLAY) $(LIB_TAP) $(LIB_SPIRV) $(LIB_SYNC) $(LIB_TRACE) include/smrast/replay/frame_driver.h include/smrast/replay/vk_device_ctx.h include/smrast_spirv_ir.h | $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -Iinclude $(VK_EXTRA_INC) bench/test_hw_vs_sw_conformance.cpp $(LIB_REPLAY) $(LIB_TAP) $(LIB_SPIRV) $(LIB_SYNC) $(LIB_TRACE) -o $@ -ldl -lpthread -lm

test-hw-vs-sw-conformance: $(BUILD_DIR)/test_hw_vs_sw_conformance $(TARGET) $(SHADERS)
	./$(BUILD_DIR)/test_hw_vs_sw_conformance

PERF_SRCS := tests/test_perf.cpp $(SPIRV_SRCS) $(TRACE_SRCS) $(SYNC_SRCS) $(TAP_SRCS)
$(BUILD_DIR)/test_perf: $(PERF_SRCS) $(UNIT_HDRS) | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Werror -Wno-missing-field-initializers -Wno-unused-const-variable -Wno-unused-parameter -Wno-unused-function -Iinclude -Ibuild $(PERF_SRCS) -o $@ -ldl -lpthread

REPLAY_EXPORT_CASES ?= all
REPLAY_EXPORT_GPU ?= 0
test-replay-export: $(BUILD_DIR)/smrast_replay
	python3 -I tests/test_quality_report.py -v && python3 -I tests/test_replay_export.py -v

test-replay-export-games: $(BUILD_DIR)/smrast_replay $(TARGET) $(SHADERS)
	python3 -I scripts/verify_replay_export.py --build-dir $(BUILD_DIR) --cases $(REPLAY_EXPORT_CASES) --gpu $(REPLAY_EXPORT_GPU)

test-perf: $(BUILD_DIR)/test_perf
	./$(BUILD_DIR)/test_perf

$(BUILD_DIR)/gen_smcl_contract: bench/gen_smcl_contract.cpp | $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -Wno-missing-field-initializers bench/gen_smcl_contract.cpp -o $@ -lvulkan -lX11

SMCL_CONTRACT_MODE ?= both
SMCL_CONTRACT_GPU ?= 0
test-smcl-contract: $(BUILD_DIR)/smrast_replay $(TARGET) $(SHADERS)
	python3 -I scripts/verify_smcl_contract.py --build-dir $(BUILD_DIR) --mode $(SMCL_CONTRACT_MODE) --gpu $(SMCL_CONTRACT_GPU)

test-vvl: $(BUILD_DIR)/test_lossless_diff $(BUILD_DIR)/test_hw_vs_sw_conformance $(BUILD_DIR)/smrast_replay $(TARGET) $(SHADERS)
	bash scripts/run_vvl_check.sh $(BUILD_DIR)

.PHONY: all libs icd tools bench test-env-manifest test-unit test-unit-asan test-unit-tsan test-unit-noknobs fuzz-smoke test-dirty-backends test-fault-injection test-spirv-exec-diff test-hw-vs-sw-conformance test-replay-export test-replay-export-games test-perf test-smcl-contract test-vvl clean

clean:
	rm -rf $(BUILD_DIR) bench/*.spv
