#pragma once
#include <cstdint>
#include <atomic>
#include <vector>
#include <vulkan/vulkan.h>

struct SmDevice;
struct SmCommandBuffer;
struct SmPipeline;
struct SmQueue;
struct SmSwapchain;
struct SmImage;
struct SmSecCmd;

// Fast-path global flag: false unless SMRAST_TAP_DIR is set in environment.
extern bool g_sm_tap_enabled;
extern std::atomic<int> g_sm_tap_mode; // 0=idle, 1=probe, 2=capture, 3=dual (same-frame pass1+pass2)

// 32-byte binary header prepended to every dumped plane (.bin)
struct SmTapFileHeader {
    uint64_t magic;      // 0x0031305041544D53ull ("SMTAP01\0")
    uint64_t frame_id;
    uint32_t rp_idx;
    uint32_t att_idx;    // 0..7 color attachment, 0xFFFF = depth, 0xFFFE = pre_ui_midpass
    uint32_t width;
    uint32_t height;
    uint32_t vk_format;
    uint32_t bpp;
};
static_assert(sizeof(SmTapFileHeader) == 40, "SmTapFileHeader size");

uint64_t sm_tap_hash_spv(const uint32_t* words, size_t count);

// Lifecycle
void sm_tap_init_env();
void sm_tap_destroy_device(SmDevice* dev);

// Recording hooks (called only when __builtin_expect(g_sm_tap_enabled, 0))
void sm_tap_on_begin_rp(SmCommandBuffer* scb);
// Returns true if this draw should be skipped (e.g. skip-hash / skip-draw filter).
// Also triggers mid-pass Pre-UI snapshot right BEFORE the first UI draw when configured.
bool sm_tap_on_draw(SmCommandBuffer* scb, uint32_t vert_or_idx_cnt, uint32_t inst_cnt, bool indexed, void (*flush_fn)(SmCommandBuffer*, bool), uint64_t ind_key = 0);
void sm_tap_stamp_vis_ids(SmCommandBuffer* scb, uint32_t slot_idx, uint32_t W, uint32_t H,
                          const uint32_t* local_to_global, uint32_t map_count, uint32_t fallback_id);
void sm_tap_on_end_rp(SmCommandBuffer* scb);

// Submit & Present hooks: track which CBs have actually been submitted to GPU before flushing staging buffers.
void sm_tap_on_submit(SmCommandBuffer* const* cbs, uint32_t count);
void sm_tap_on_present(SmQueue* q, SmSwapchain* sc, SmImage* present_img);

// Same-frame dual-execute hooks (mode == 3): mirror primary CB commands for Pass 2 replay with player-draw filter
void sm_tap_register_dual_cb(SmCommandBuffer* scb, std::vector<SmSecCmd>&& cmds);
void sm_tap_set_dual_replay_fn(void (*fn)(SmQueue* q, const std::vector<const std::vector<SmSecCmd>*>& cbs));
bool sm_tap_is_pass2_active();
bool sm_tap_pass2_preui_done();
void sm_tap_on_submit_sync(VkFence fence, const VkSemaphoreSubmitInfo* sig_sems, uint32_t sig_cnt);
bool sm_tap_is_fence_held(VkFence f);
// Returns true if the caller may proceed to driver wait; returns false (with VK_TIMEOUT) on non-blocking timeout==0 poll of held sync.
bool sm_tap_wait_if_fences_held(uint32_t n, const VkFence* f, VkBool32 wait_all, uint64_t timeout_ns);
uint64_t sm_tap_clamp_sem_value(VkSemaphore s, uint64_t val);
bool sm_tap_wait_if_sems_held(const VkSemaphoreWaitInfo* wi, uint64_t timeout_ns);
