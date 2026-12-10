#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Decompresses an Oodle Kraken/Mermaid/Selkie/Leviathan/BitKnit/LZNA block.
// Caller MUST provide at least 64 bytes of readable padding past `src + src_len`
// and at least 64 bytes of writable padding past `dst + dst_len` (SAFE_SPACE).
// Returns decompressed byte count on success, or -1 on error.
int ooz_decompress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_len);

#ifdef __cplusplus
}
#endif
