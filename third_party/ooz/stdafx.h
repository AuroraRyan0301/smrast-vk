#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <assert.h>
#include <x86intrin.h>
#include <algorithm>
#define __forceinline inline __attribute__((always_inline))
typedef uint8_t byte;
typedef uint8_t uint8;
typedef uint16_t uint16;
typedef int16_t int16;
typedef uint32_t uint32;
typedef int32_t int32;
typedef uint64_t uint64;
typedef int64_t int64;
typedef unsigned int uint;
typedef int64_t __int64;
typedef uint32_t DWORD;
typedef uint8_t BYTE;
inline uint16 _byteswap_ushort(uint16 x) { return __builtin_bswap16(x); }
inline uint32 _byteswap_ulong(uint32 x) { return __builtin_bswap32(x); }
inline uint64 _byteswap_uint64(uint64 x) { return __builtin_bswap64(x); }
inline unsigned char _BitScanForward(unsigned long* idx, uint32 mask) { if (!mask) return 0; *idx = __builtin_ctz(mask); return 1; }
inline unsigned char _BitScanReverse(unsigned long* idx, uint32 mask) { if (!mask) return 0; *idx = 31 - __builtin_clz(mask); return 1; }
#ifndef _TRUNCATE
#define _TRUNCATE ((size_t)-1)
#endif
