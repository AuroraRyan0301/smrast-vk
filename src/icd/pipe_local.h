// pipe_local.h — Internal declarations shared across split smrast_pipelines.cpp units
#pragma once

#include "smrast_icd_internal.h"
#include "smrast/shader_telemetry.h"
#include "smrast_batch_plan.h"
#include "smrast_spirv_defs.h"


#pragma GCC visibility push(hidden)

bool sm_pipe_may_use_m4(const SmPipeline* sp);
void sm_enqueue_async_compile(SmDevice* dev, SmPipeline* sp, uint8_t kind);
VkResult sm_create_fs_mode_pipe(SmDevice* dev, VkShaderModule mod, VkPipelineLayout layout, const VkSpecializationInfo* user_spec, uint32_t mode, VkPipeline* out_pipe, uint32_t seq_id = 0u);
bool sm_create_stage_compute_pipe(SmDevice* dev, const std::vector<uint32_t>& spv, const VkSpecializationInfo* spec, VkPipelineLayout layout, const char* stage_name, VkPipeline* out_pipe);
bool sm_compile_gfx_vs_stage(SmDevice* dev, SmPipeline* sp, const SmPendingGfxCompile& P, const std::vector<uint32_t>* vs_spv_ptr, const VkSpecializationInfo* vs_spec, SmVsLowerMeta& vs_meta);
void sm_release_pipeline(SmDevice* dev, SmPipeline* sp);


#pragma GCC visibility pop
