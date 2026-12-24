#pragma once
#include <cstdint>
#include <vector>

struct SmSecCmd {
    enum Type {
        BIND_PIPE, BIND_DS, PUSH_CONST, SET_VP, SET_SC, SET_CULL, SET_FF, SET_TOPO,
        SET_DTEST, SET_DWRITE, SET_DOP, SET_DB_EN, SET_DB, SET_STEST, SET_SOP,
        SET_SREF, SET_SCMASK, SET_SWMASK, SET_DBIAS_EN, SET_DBIAS, SET_RDISC,
        SET_PREST, SET_LW, SET_LSTIP, SET_BCONST, BIND_VB, BIND_IB, DRAW, DRAW_IDX,
        DRAW_IND, DRAW_IDX_IND, CLEAR_ATT, BEGIN_Q, END_Q, DISPATCH, DISPATCH_IND, BARRIER,
        BEGIN_REND, END_REND, COPY_IMG_TO_BUF, COPY_BUF_TO_IMG, COPY_BUF,
        FILL_BUF, UPD_BUF, CLR_COL, CLR_DEP, BLIT_IMG, PUSH_DESC, BIND_VB2_STRIDE,
        BEGIN_RP, END_RP, COPY_IMG, RESOLVE_IMG,
        SET_DBIAS2, SET_CWE, SET_DRECT, SET_DRECT_EN, SET_DRECT_MODE,
        SET_VTX_IN, EXEC_CMDS, BEGIN_Q_IDX, END_Q_IDX,
        SET_SAMPLE_LOCS, SET_VRS, SET_REND_ATT_LOCS, SET_REND_IN_ATT_IDXS,
        DRAW_MESH_TASKS, DRAW_MESH_TASKS_IND, DRAW_MESH_TASKS_IND_CNT,
        DRAW_IND_CNT, DRAW_IDX_IND_CNT, BEGIN_COND_REND, END_COND_REND,
        // v4.0: Queries, Ray Tracing (AS + TraceRays), Micromaps (append-only for v2/v3 compat!)
        RESET_QPOOL, COPY_QPOOL_RES, WRITE_TS, WRITE_TS2,
        BUILD_AS, BUILD_AS_IND, COPY_AS, WRITE_AS_PROPS,
        TRACE_RAYS, TRACE_RAYS_IND, TRACE_RAYS_IND2, SET_RT_STACK_SIZE,
        BUILD_MICROMAP,
        // v4.0.1: EDS3 RasterizationSamples & EDS2 PatchControlPoints (append-only!)
        SET_RAST_SAMPLES, SET_PATCH_CP,
        // v4.0.2: Multi-subpass render pass transitions (append-only!)
        NEXT_SUBPASS
    } type;
    uint32_t u[8] = {0};
    int32_t  i[4] = {0};
    float    f[4] = {0.f};
    uint64_t h[4] = {0};
    uint64_t off[2] = {0};
    std::vector<uint8_t> blob;
    std::vector<uint32_t> dyn_offs;
    // Non-owning view into immutable CB stream buffer (used in hot replay decode to skip memcpy).
    // Call materialize_blob() before storing a SmSecCmd beyond the lifetime of the source CB buffer.
    const uint8_t* blob_view_ptr = nullptr;
    uint32_t       blob_view_len = 0u;
    const uint8_t* blob_data() const noexcept { return blob_view_ptr ? blob_view_ptr : blob.data(); }
    size_t         blob_size() const noexcept { return blob_view_ptr ? static_cast<size_t>(blob_view_len) : blob.size(); }
    bool           blob_empty() const noexcept { return blob_view_ptr ? (blob_view_len == 0u) : blob.empty(); }
    void materialize_blob() {
        if (blob_view_ptr) {
            blob.assign(blob_view_ptr, blob_view_ptr + blob_view_len);
            blob_view_ptr = nullptr;
            blob_view_len = 0u;
        }
    }
};
