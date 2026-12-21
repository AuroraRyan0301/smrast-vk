#pragma once
// Internal cross-TU helpers shared by src/smrast_rt*.cpp
#include "smrast_internal.h"
#include "smrast_icd_internal.h"
#include "smrast_rt.h"
#include <cstdint>
#include <string>
#include <vector>

void sm_rt_barrier(SmCommandBuffer* scb);
void sm_preprocess_rq_posfetch_spirv(std::vector<uint32_t>& spv);
void sm_preprocess_ser_spirv(std::vector<uint32_t>& spv);
std::string sm_strip_dummy_fn_def(const std::string& glsl, const std::string& fn_prefix);
extern const char* const kSmRayQueryRuntimeGlsl;
