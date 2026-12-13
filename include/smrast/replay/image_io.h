#pragma once
// Checked PPM / image output helpers extracted from smrast_replay.cpp (P1-01/P1-03).

#include <cstdint>
#include <string>
#include <vulkan/vulkan.h>

namespace smrast::replay {

bool write_ppm(const std::string& path, uint32_t w, uint32_t h, const uint8_t* rgba, VkFormat fmt);

} // namespace smrast::replay
