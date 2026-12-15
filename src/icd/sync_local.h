// sync_local.h — Internal declarations shared across split smrast_cmdbuf_sync.cpp units
#pragma once

#include "smrast_cmdbuf_internal.h"


#pragma GCC visibility push(hidden)

void sm_barrier2_flush_deferred_and_waves(SmCommandBuffer* scb, const VkDependencyInfo* di);


#pragma GCC visibility pop
