#pragma once
// Per-CB transient recording context shared across seccmd_recorder*.cpp
#include "smrast/replay/replay_engine.h"

namespace smrast::replay {

struct SecCmdRecCtx {
    VkBuffer last_vb[16]{};
    VkDeviceSize last_vb_off[16]{};
    bool ended_suspended = false;
    bool active_cr = false;
    bool has_gfx_pipe = false;
    bool has_comp_pipe = false;
    uint64_t cur_comp_pipe_id_vvl = 0ull;
    VkPipelineLayout cur_comp_set_pls[8]{};
    uint64_t cur_comp_set_dsids[8]{};
    std::vector<VkReplayEngine::CompDsRestore> comp_ds_restores;
    VkConditionalRenderingBeginInfoEXT cur_cr{VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT};
    SmSecCmd last_gfx_ds_cmds[4]{};
    bool     has_last_gfx_ds[4]{false, false, false, false};
    SmSecCmd last_ib_cmd{}; bool has_last_ib_cmd = false;
    SmSecCmd last_vp_cmd{}; bool has_last_vp_cmd = false;
    SmSecCmd last_sc_cmd{}; bool has_last_sc_cmd = false;
    float    last_bconst[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool     has_last_bconst = false;
    bool     rp7_rec = false;
    uint64_t rp7_init_pipe = 0ull;
    SmSecCmd rp7_init_ds[4]{}; bool rp7_init_has_ds[4]{false, false, false, false};
    VkBuffer rp7_init_vb[16]{}; VkDeviceSize rp7_init_vbo[16]{};
    SmSecCmd rp7_init_ib{}; bool rp7_init_has_ib = false;
    SmSecCmd rp7_init_vp{}; bool rp7_init_has_vp = false;
    SmSecCmd rp7_init_sc{}; bool rp7_init_has_sc = false;
    VkRenderingInfo           rp7_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    VkRenderingAttachmentInfo rp7_dep{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    VkRenderingAttachmentInfo rp7_stn{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    bool     rp7_has_dep = false, rp7_has_stn = false;
    VkFormat rp7_dep_fmt = VK_FORMAT_UNDEFINED;
    std::vector<SmSecCmd> rp7_cmds;
    std::vector<uint32_t> rp7_dids;

    bool tap_on = false;
    bool tap_norm = false;
    bool tap_id = false;
    bool tap_hide = false;
    bool want_rp7_save = false;
    bool track_cb_span = false;
    bool span_has_buf_se = false;
    bool tap_hide_cont = false;
    bool disable_rp7_global = false;
    const Cursor* cur_cursor = nullptr;
    uint32_t cur_idx = 0u;
    uint32_t cur_n = 0u;

    VkRenderingInfo saved_ri{};
    std::vector<VkRenderingAttachmentInfo> saved_cols;
    VkRenderingAttachmentInfo saved_dep{}, saved_stn{};
    bool saved_has_dep = false, saved_has_stn = false;
};

} // namespace smrast::replay
