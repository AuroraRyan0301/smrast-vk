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
        DRAW_MESH_TASKS, DRAW_MESH_TASKS_IND, DRAW_MESH_TASKS_IND_CNT
    } type;
    uint32_t u[8] = {0};
    int32_t  i[4] = {0};
    float    f[4] = {0.f};
    uint64_t h[4] = {0};
    uint64_t off[2] = {0};
    std::vector<uint8_t> blob;
    std::vector<uint32_t> dyn_offs;
};
