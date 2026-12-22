// bench/test_rt_sw.cpp — Hardware RT vs Pure-Compute Software Ray Tracing Differential Test & Benchmark
// Tests VK_KHR_acceleration_structure + VK_KHR_ray_query:
//   - Multi-geometry indexed BLAS (opaque + non-opaque alpha-test + procedural AABB sphere)
//   - Multi-instance transformed TLAS (rotation/translation/scale, instanceCustomIndex, cullMask)
//   - Primary rays + RT shadows (TerminateOnFirstHit) + candidate Confirm/GenerateIntersection
//   - Throughput benchmark (MRays/s) on 20k-triangle sphere grid

#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#define VK_CHECK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { \
    fprintf(stderr, "VK_CHECK failed (%d) at line %d: %s\n", (int)_r, __LINE__, #x); exit(1); } } while (0)

static std::vector<uint32_t> load_spv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Failed to open %s\n", path); exit(1); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint32_t> v(sz / 4);
    f.read((char*)v.data(), sz);
    return v;
}

static uint32_t find_mem(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags req) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    fprintf(stderr, "No memory type for bits=0x%x req=0x%x\n", bits, req);
    exit(1);
}

struct Buf {
    VkBuffer b = VK_NULL_HANDLE;
    VkDeviceMemory m = VK_NULL_HANDLE;
    VkDeviceAddress bda = 0;
    void* ptr = nullptr;
    VkDeviceSize sz = 0;
};

static Buf create_buf(VkDevice dev, VkPhysicalDevice pd, VkDeviceSize sz,
                      VkBufferUsageFlags usage, VkMemoryPropertyFlags props, const void* init = nullptr) {
    Buf out{};
    out.sz = sz;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz,
        usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, VK_SHARING_MODE_EXCLUSIVE};
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &out.b));
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, out.b, &mr);
    VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
        VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, mr.size, find_mem(pd, mr.memoryTypeBits, props)};
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &out.m));
    VK_CHECK(vkBindBufferMemory(dev, out.b, out.m, 0));
    VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, out.b};
    out.bda = vkGetBufferDeviceAddress(dev, &bdai);
    if (props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        VK_CHECK(vkMapMemory(dev, out.m, 0, sz, 0, &out.ptr));
        if (init) memcpy(out.ptr, init, sz);
    }
    return out;
}

int main(int argc, char** argv) {
    const char* dump_path = nullptr;
    bool stress_mesh = false;
    bool test_overflow = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) dump_path = argv[++i];
        else if (strcmp(argv[i], "--stress") == 0) stress_mesh = true;
        else if (strcmp(argv[i], "--test-overflow") == 0) test_overflow = true;
    }

    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "test_rt_sw", 1, "smrast", 1, VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr};
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t pdc = 0;
    vkEnumeratePhysicalDevices(inst, &pdc, nullptr);
    std::vector<VkPhysicalDevice> pds(pdc);
    vkEnumeratePhysicalDevices(inst, &pdc, pds.data());
    VkPhysicalDevice pd = pds[0];
    VkPhysicalDeviceProperties pdp{};
    vkGetPhysicalDeviceProperties(pd, &pdp);
    printf("[test_rt_sw] GPU: %s\n", pdp.deviceName);

    uint32_t qfc = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfc, nullptr);
    std::vector<VkQueueFamilyProperties> qfps(qfc);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfc, qfps.data());
    uint32_t qfi = 0;
    for (uint32_t i = 0; i < qfc; ++i) if (qfps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qfi, 1, &prio};

    VkPhysicalDeviceRayQueryFeaturesKHR rqf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR, nullptr, VK_TRUE};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR asf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &rqf};
    asf.accelerationStructure = VK_TRUE;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &asf};
    f12.bufferDeviceAddress = VK_TRUE;
    f12.scalarBlockLayout = VK_TRUE;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
    f2.features.shaderInt64 = VK_TRUE;

    const char* exts[] = {
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
    };
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qci, 0, nullptr, 3, exts, nullptr};
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qfi, 0, &q);

    auto pfnGetASBuildSizes = (PFN_vkGetAccelerationStructureBuildSizesKHR)vkGetDeviceProcAddr(dev, "vkGetAccelerationStructureBuildSizesKHR");
    auto pfnCreateAS        = (PFN_vkCreateAccelerationStructureKHR)vkGetDeviceProcAddr(dev, "vkCreateAccelerationStructureKHR");
    auto pfnDestroyAS       = (PFN_vkDestroyAccelerationStructureKHR)vkGetDeviceProcAddr(dev, "vkDestroyAccelerationStructureKHR");
    auto pfnGetASAddr       = (PFN_vkGetAccelerationStructureDeviceAddressKHR)vkGetDeviceProcAddr(dev, "vkGetAccelerationStructureDeviceAddressKHR");
    auto pfnCmdBuildAS      = (PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr(dev, "vkCmdBuildAccelerationStructuresKHR");
    if (!pfnGetASBuildSizes || !pfnCreateAS || !pfnGetASAddr || !pfnCmdBuildAS) {
        fprintf(stderr, "Missing RT KHR entrypoints!\n");
        return 1;
    }

    VkCommandPool cp = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qfi};
    VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &cp));
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));

    const VkMemoryPropertyFlags host_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    // 1. Build Cube BLAS (12 opaque triangles, indexed) + Non-Opaque Quad BLAS (2 tris) + Procedural AABB Sphere BLAS (1 AABB)
    const float cube_v[] = {
        -1,-1,-1,  1,-1,-1,  1, 1,-1, -1, 1,-1,
        -1,-1, 1,  1,-1, 1,  1, 1, 1, -1, 1, 1
    };
    const uint32_t cube_i[] = {
        0,2,1, 0,3,2,  4,5,6, 4,6,7,
        0,1,5, 0,5,4,  2,3,7, 2,7,6,
        0,4,7, 0,7,3,  1,2,6, 1,6,5
    };
    Buf vb_cube = create_buf(dev, pd, sizeof(cube_v), VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, host_flags, cube_v);
    Buf ib_cube = create_buf(dev, pd, sizeof(cube_i), VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, host_flags, cube_i);

    const float quad_v[] = { -1.4f,-1.0f,0.0f,  1.4f,-1.0f,0.0f,  1.4f,1.2f,0.0f,  -1.4f,1.2f,0.0f };
    const uint32_t quad_i[] = { 0,1,2, 0,2,3 };
    Buf vb_quad = create_buf(dev, pd, sizeof(quad_v), VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, host_flags, quad_v);
    Buf ib_quad = create_buf(dev, pd, sizeof(quad_i), VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, host_flags, quad_i);

    const VkAabbPositionsKHR sphere_aabb = {-1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f};
    Buf ab_sphere = create_buf(dev, pd, sizeof(sphere_aabb), VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, host_flags, &sphere_aabb);

    auto build_blas = [&](const VkAccelerationStructureGeometryKHR& geom, uint32_t prim_cnt,
                          VkAccelerationStructureKHR& out_as, Buf& out_buf, VkDeviceAddress& out_bda) {
        VkAccelerationStructureBuildGeometryInfoKHR bgi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        bgi.geometryCount = 1;
        bgi.pGeometries = &geom;
        VkAccelerationStructureBuildSizesInfoKHR sz{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        pfnGetASBuildSizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, &prim_cnt, &sz);
        const VkDeviceSize as_sz = test_overflow ? 64ull : sz.accelerationStructureSize;
        out_buf = create_buf(dev, pd, as_sz, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Buf scr = create_buf(dev, pd, std::max<VkDeviceSize>(sz.buildScratchSize, 4096) + 512, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkAccelerationStructureCreateInfoKHR asci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR, nullptr, 0, out_buf.b, 0, as_sz, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR};
        VK_CHECK(pfnCreateAS(dev, &asci, nullptr, &out_as));
        bgi.dstAccelerationStructure = out_as;
        bgi.scratchData.deviceAddress = (scr.bda + 255ull) & ~255ull;
        VkAccelerationStructureBuildRangeInfoKHR rng{prim_cnt, 0, 0, 0};
        const VkAccelerationStructureBuildRangeInfoKHR* prng = &rng;

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        pfnCmdBuildAS(cb, 1, &bgi, &prng);
        VK_CHECK(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb};
        VK_CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(q));
        vkDestroyBuffer(dev, scr.b, nullptr); vkFreeMemory(dev, scr.m, nullptr);

        VkAccelerationStructureDeviceAddressInfoKHR dai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, nullptr, out_as};
        out_bda = pfnGetASAddr(dev, &dai);
    };

    VkAccelerationStructureGeometryKHR g_cube{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    g_cube.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    g_cube.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    g_cube.geometry.triangles = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR, nullptr,
        VK_FORMAT_R32G32B32_SFLOAT, {vb_cube.bda}, 12, 7, VK_INDEX_TYPE_UINT32, {ib_cube.bda}, {0}};

    VkAccelerationStructureGeometryKHR g_quad{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    g_quad.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    g_quad.flags = 0; // non-opaque! tests candidate confirm intersection
    g_quad.geometry.triangles = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR, nullptr,
        VK_FORMAT_R32G32B32_SFLOAT, {vb_quad.bda}, 12, 3, VK_INDEX_TYPE_UINT32, {ib_quad.bda}, {0}};

    VkAccelerationStructureGeometryKHR g_aabb{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    g_aabb.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
    g_aabb.flags = 0;
    g_aabb.geometry.aabbs = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR, nullptr, {ab_sphere.bda}, sizeof(VkAabbPositionsKHR)};

    // Optional high-poly 20,480-triangle UV sphere BLAS (exercises multi-tile GPU bitonic sort n_pow2=32768 & deep LBVH!)
    std::vector<float> hp_v;
    std::vector<uint32_t> hp_i;
    if (stress_mesh) {
        const uint32_t rings = 80, segs = 128;
        for (uint32_t r = 0; r <= rings; ++r) {
            float phi = 3.14159265f * (float)r / (float)rings;
            float sp = sinf(phi), cp = cosf(phi);
            for (uint32_t s = 0; s <= segs; ++s) {
                float th = 6.2831853f * (float)s / (float)segs;
                hp_v.push_back(sp * cosf(th));
                hp_v.push_back(cp);
                hp_v.push_back(sp * sinf(th));
            }
        }
        for (uint32_t r = 0; r < rings; ++r) {
            for (uint32_t s = 0; s < segs; ++s) {
                uint32_t a = r * (segs + 1) + s;
                uint32_t b = a + (segs + 1);
                hp_i.push_back(a); hp_i.push_back(b); hp_i.push_back(a + 1);
                hp_i.push_back(a + 1); hp_i.push_back(b); hp_i.push_back(b + 1);
            }
        }
    }
    Buf vb_hp = stress_mesh ? create_buf(dev, pd, hp_v.size() * 4, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, host_flags, hp_v.data()) : Buf{};
    Buf ib_hp = stress_mesh ? create_buf(dev, pd, hp_i.size() * 4, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, host_flags, hp_i.data()) : Buf{};

    VkAccelerationStructureKHR blas_cube = VK_NULL_HANDLE, blas_quad = VK_NULL_HANDLE, blas_aabb = VK_NULL_HANDLE, blas_hp = VK_NULL_HANDLE;
    Buf blas_cube_b, blas_quad_b, blas_aabb_b, blas_hp_b;
    VkDeviceAddress blas_cube_bda = 0, blas_quad_bda = 0, blas_aabb_bda = 0, blas_hp_bda = 0;
    build_blas(g_cube, 12, blas_cube, blas_cube_b, blas_cube_bda);
    build_blas(g_quad, 2,  blas_quad, blas_quad_b, blas_quad_bda);
    build_blas(g_aabb, 1,  blas_aabb, blas_aabb_b, blas_aabb_bda);
    if (stress_mesh) {
        VkAccelerationStructureGeometryKHR g_hp{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        g_hp.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        g_hp.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
        g_hp.geometry.triangles = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR, nullptr,
            VK_FORMAT_R32G32B32_SFLOAT, {vb_hp.bda}, 12, (uint32_t)(hp_v.size() / 3 - 1), VK_INDEX_TYPE_UINT32, {ib_hp.bda}, {0}};
        auto bt0 = std::chrono::high_resolution_clock::now();
        build_blas(g_hp, (uint32_t)(hp_i.size() / 3), blas_hp, blas_hp_b, blas_hp_bda);
        auto bt1 = std::chrono::high_resolution_clock::now();
        double bms = std::chrono::duration<double, std::milli>(bt1 - bt0).count();
        printf("[test_rt_sw] Stress BLAS build (%u tris): %.3f ms\n", (uint32_t)(hp_i.size() / 3), bms);
    }

    // 2. Build TLAS with 5 instances:
    //   0: Floor plane (scaled cube, customIdx=1, mask=0xFF)
    //   1: Rotated red cube (customIdx=2, mask=0xFF)
    //   2: Non-opaque checkerboard cutout quad in front of cube (customIdx=3, mask=0xFF)
    //   3: Procedural AABB sphere (customIdx=4, mask=0xFF)
    //   4: Hidden masked cube (customIdx=5, mask=0x02 -> culled by ray mask 0x01!)
    VkAccelerationStructureInstanceKHR insts[5]{};
    // 0: Floor at y=-1.5 (8x0.1x8)
    insts[0].transform = {{{8,0,0,0}, {0,0.1f,0,-1.5f}, {0,0,8,0}}};
    insts[0].instanceCustomIndex = 1; insts[0].mask = 0xFF; insts[0].flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    insts[0].accelerationStructureReference = blas_cube_bda;
    // 1: Rotated cube (or 20,480-tri high-poly UV sphere in --stress mode) at (-1.6, -0.4, -0.5)
    float c = cosf(0.6f), s = sinf(0.6f);
    insts[1].transform = {{{c,0,s,-1.6f}, {0,1,0,-0.4f}, {-s,0,c,-0.5f}}};
    insts[1].instanceCustomIndex = 2; insts[1].mask = 0xFF; insts[1].flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    insts[1].accelerationStructureReference = stress_mesh ? blas_hp_bda : blas_cube_bda;
    // 2: Checkerboard non-opaque quad at (0.0, -0.3, 1.3)
    insts[2].transform = {{{0.9f,0,0,0.0f}, {0,0.9f,0,-0.3f}, {0,0,1,1.3f}}};
    insts[2].instanceCustomIndex = 3; insts[2].mask = 0xFF; insts[2].flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    insts[2].accelerationStructureReference = blas_quad_bda;
    // 3: Procedural sphere at (1.7, -0.4, -0.3)
    insts[3].transform = {{{1.0f,0,0,1.7f}, {0,1.0f,0,-0.4f}, {0,0,1.0f,-0.3f}}};
    insts[3].instanceCustomIndex = 4; insts[3].mask = 0xFF; insts[3].flags = 0;
    insts[3].accelerationStructureReference = blas_aabb_bda;
    // 4: Masked-out cube right in front of camera (must NOT appear when ray cullMask = 0x01!)
    insts[4].transform = {{{0.5f,0,0,0.0f}, {0,0.5f,0,0.0f}, {0,0,0.5f,3.0f}}};
    insts[4].instanceCustomIndex = 5; insts[4].mask = 0x02; insts[4].flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    insts[4].accelerationStructureReference = blas_cube_bda;

    Buf inst_buf = create_buf(dev, pd, sizeof(insts), VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, host_flags, insts);
    VkAccelerationStructureGeometryKHR g_tlas{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    g_tlas.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    g_tlas.geometry.instances = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR, nullptr, VK_FALSE, {inst_buf.bda}};
    uint32_t inst_cnt = 5;
    VkAccelerationStructureBuildGeometryInfoKHR tgi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    tgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    tgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    tgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    tgi.geometryCount = 1;
    tgi.pGeometries = &g_tlas;
    VkAccelerationStructureBuildSizesInfoKHR tsz{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    pfnGetASBuildSizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tgi, &inst_cnt, &tsz);
    const VkDeviceSize tlas_as_sz = test_overflow ? 64ull : tsz.accelerationStructureSize;
    Buf tlas_buf = create_buf(dev, pd, tlas_as_sz, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buf tlas_scr = create_buf(dev, pd, std::max<VkDeviceSize>(tsz.buildScratchSize, 4096) + 512, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
    VkAccelerationStructureCreateInfoKHR tci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR, nullptr, 0, tlas_buf.b, 0, tlas_as_sz, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR};
    VK_CHECK(pfnCreateAS(dev, &tci, nullptr, &tlas));
    tgi.dstAccelerationStructure = tlas;
    tgi.scratchData.deviceAddress = (tlas_scr.bda + 255ull) & ~255ull;
    VkAccelerationStructureBuildRangeInfoKHR trng{inst_cnt, 0, 0, 0};
    const VkAccelerationStructureBuildRangeInfoKHR* ptrng = &trng;

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    pfnCmdBuildAS(cb, 1, &tgi, &ptrng);
    VK_CHECK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb};
    VK_CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(q));

    // 3. Dispatch 512x512 RayQuery compute shader
    const uint32_t W = 512, H = 512;
    Buf out_buf = create_buf(dev, pd, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_flags);
    memset(out_buf.ptr, 0, W * H * 4);

    VkDescriptorSetLayoutBinding binds[2] = {
        {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, binds};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

    VkDescriptorPoolSize ps[2] = {
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 2, ps};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));

    VkWriteDescriptorSetAccelerationStructureKHR was{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR, nullptr, 1, &tlas};
    VkDescriptorBufferInfo obi{out_buf.b, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet ws[2] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &was, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, nullptr, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &obi, nullptr},
    };
    vkUpdateDescriptorSets(dev, 2, ws, 0, nullptr);

    auto spv = load_spv("bench/rt_rayquery.comp.spv");
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size() * 4, spv.data()};
    VkShaderModule sm = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &sm));
    VkComputePipelineCreateInfo cpci2{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr},
        pl, VK_NULL_HANDLE, -1};
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci2, nullptr, &pipe));

    // Warmup + timed 50 iterations
    auto run_once = [&]() {
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
        vkCmdDispatch(cb, W / 8, H / 8, 1);
        VK_CHECK(vkEndCommandBuffer(cb));
        VK_CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(q));
    };
    run_once();
    auto t0 = std::chrono::high_resolution_clock::now();
    const int ITERS = 50;
    for (int i = 0; i < ITERS; ++i) run_once();
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;
    double mrays = (double)(W * H * 2) / (ms * 1e3); // primary + shadow rays

    const uint8_t* px = reinterpret_cast<const uint8_t*>(out_buf.ptr);
    uint32_t cnt_floor = 0, cnt_cube = 0, cnt_quad = 0, cnt_sphere = 0, cnt_shadow = 0, cnt_masked = 0;
    uint64_t hash = 14695981039346656037ULL;
    for (uint32_t i = 0; i < W * H; ++i) {
        uint8_t r = px[i * 4 + 0], g = px[i * 4 + 1], b = px[i * 4 + 2], a = px[i * 4 + 3];
        hash = (hash ^ r) * 1099511628211ULL;
        hash = (hash ^ g) * 1099511628211ULL;
        hash = (hash ^ b) * 1099511628211ULL;
        if (a == 1) cnt_floor++;
        else if (a == 2) cnt_cube++;
        else if (a == 3) cnt_quad++;
        else if (a == 4) cnt_sphere++;
        else if (a == 5) cnt_masked++;
        if (a == 1 && r < 90) cnt_shadow++;
    }
    printf("[test_rt_sw] %ux%u avg=%.3f ms (%.1f MRays/s) | floor=%u shadow=%u cube=%u cutout_quad=%u proc_sphere=%u masked_bad=%u | hash=%016llx\n",
           W, H, ms, mrays, cnt_floor, cnt_shadow, cnt_cube, cnt_quad, cnt_sphere, cnt_masked, (unsigned long long)hash);

    if (dump_path) {
        std::ofstream of(dump_path, std::ios::binary);
        of.write((const char*)px, W * H * 4);
        printf("[test_rt_sw] Dumped raw RGBA to %s\n", dump_path);
    }

    bool pass = (cnt_floor > 20000 && cnt_shadow > 2000 && cnt_cube > 5000 &&
                 cnt_quad > 2000 && cnt_sphere > 5000 && cnt_masked == 0);
    printf("[test_rt_sw] %s\n", pass ? "PASS" : "FAIL");

    vkDestroyPipeline(dev, pipe, nullptr);
    vkDestroyShaderModule(dev, sm, nullptr);
    vkDestroyDescriptorPool(dev, dp, nullptr);
    vkDestroyPipelineLayout(dev, pl, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    pfnDestroyAS(dev, tlas, nullptr);
    pfnDestroyAS(dev, blas_cube, nullptr);
    pfnDestroyAS(dev, blas_quad, nullptr);
    pfnDestroyAS(dev, blas_aabb, nullptr);
    vkDestroyCommandPool(dev, cp, nullptr);
    vkDestroyDevice(dev, dev ? nullptr : nullptr);
    vkDestroyInstance(inst, nullptr);
    return pass ? 0 : 1;
}
