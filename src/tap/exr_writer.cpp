#include "smrast/tap/exr_writer.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sstream>

namespace smrast::tap {

namespace {

inline void push_u8(std::vector<uint8_t>& b, uint8_t v) { b.push_back(v); }
inline void push_i32(std::vector<uint8_t>& b, int32_t v) {
    uint8_t tmp[4]; std::memcpy(tmp, &v, 4); b.insert(b.end(), tmp, tmp + 4);
}
inline void push_u32(std::vector<uint8_t>& b, uint32_t v) {
    uint8_t tmp[4]; std::memcpy(tmp, &v, 4); b.insert(b.end(), tmp, tmp + 4);
}
inline void push_u64(std::vector<uint8_t>& b, uint64_t v) {
    uint8_t tmp[8]; std::memcpy(tmp, &v, 8); b.insert(b.end(), tmp, tmp + 8);
}
inline void push_f32(std::vector<uint8_t>& b, float v) {
    uint8_t tmp[4]; std::memcpy(tmp, &v, 4); b.insert(b.end(), tmp, tmp + 4);
}
inline void push_cstr(std::vector<uint8_t>& b, const std::string& s) {
    b.insert(b.end(), s.begin(), s.end());
    b.push_back(0u);
}

inline size_t pixel_type_bytes(ExrPixelType t) {
    switch (t) {
        case ExrPixelType::UINT:  return 4u;
        case ExrPixelType::HALF:  return 2u;
        case ExrPixelType::FLOAT: return 4u;
    }
    return 4u;
}

void push_attr(std::vector<uint8_t>& out, const std::string& name, const std::string& type,
               const std::vector<uint8_t>& payload) {
    push_cstr(out, name);
    push_cstr(out, type);
    push_i32(out, static_cast<int32_t>(payload.size()));
    out.insert(out.end(), payload.begin(), payload.end());
}

void push_attr_str(std::vector<uint8_t>& out, const std::string& name, const std::string& val) {
    std::vector<uint8_t> p(val.begin(), val.end());
    push_attr(out, name, "string", p);
}

void push_attr_u8(std::vector<uint8_t>& out, const std::string& name, const std::string& type, uint8_t v) {
    push_attr(out, name, type, {v});
}

void push_attr_i32(std::vector<uint8_t>& out, const std::string& name, int32_t v) {
    std::vector<uint8_t> p; push_i32(p, v);
    push_attr(out, name, "int", p);
}

void push_attr_f32(std::vector<uint8_t>& out, const std::string& name, float v) {
    std::vector<uint8_t> p; push_f32(p, v);
    push_attr(out, name, "float", p);
}

void push_attr_v2f(std::vector<uint8_t>& out, const std::string& name, float x, float y) {
    std::vector<uint8_t> p; push_f32(p, x); push_f32(p, y);
    push_attr(out, name, "v2f", p);
}

void push_attr_box2i(std::vector<uint8_t>& out, const std::string& name, int32_t x0, int32_t y0, int32_t x1, int32_t y1) {
    std::vector<uint8_t> p; push_i32(p, x0); push_i32(p, y0); push_i32(p, x1); push_i32(p, y1);
    push_attr(out, name, "box2i", p);
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4u);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

} // namespace

uint32_t cryptomatte_murmurhash3_32(const void* data, size_t len, uint32_t seed) noexcept {
    const uint8_t* bytes = static_cast<const uint8_t*>(data);
    const size_t nblocks = len / 4u;
    uint32_t h1 = seed;
    constexpr uint32_t c1 = 0xcc9e2d51u;
    constexpr uint32_t c2 = 0x1b873593u;
    auto rotl32 = [](uint32_t x, int r) -> uint32_t { return (x << r) | (x >> (32 - r)); };

    for (size_t i = 0; i < nblocks; ++i) {
        uint32_t k1 = 0u;
        std::memcpy(&k1, bytes + i * 4u, 4u);
        k1 *= c1;
        k1 = rotl32(k1, 15);
        k1 *= c2;
        h1 ^= k1;
        h1 = rotl32(h1, 13);
        h1 = h1 * 5u + 0xe6546b64u;
    }
    const uint8_t* tail = bytes + nblocks * 4u;
    uint32_t k1 = 0u;
    switch (len & 3u) {
        case 3u: k1 ^= static_cast<uint32_t>(tail[2]) << 16u; [[fallthrough]];
        case 2u: k1 ^= static_cast<uint32_t>(tail[1]) << 8u;  [[fallthrough]];
        case 1u: k1 ^= static_cast<uint32_t>(tail[0]);
                 k1 *= c1; k1 = rotl32(k1, 15); k1 *= c2; h1 ^= k1; break;
        default: break;
    }
    h1 ^= static_cast<uint32_t>(len);
    h1 ^= h1 >> 16u;
    h1 *= 0x85ebca6bu;
    h1 ^= h1 >> 13u;
    h1 *= 0xc2b2ae35u;
    h1 ^= h1 >> 16u;
    return h1;
}

float cryptomatte_hash_to_float(uint32_t hash) noexcept {
    // Official Cryptomatte uint32_to_float32:
    // keep mantissa bits [0..22], shift exponent away from 0 (subnormal) and 255 (Inf/NaN).
    uint32_t m = hash << 9u >> 9u;
    uint32_t e = (hash >> 23u) & 0xFFu;
    if (e == 0u) e = 1u;
    else if (e == 255u) e = 254u;
    uint32_t bits = (hash & 0x80000000u) | (e << 23u) | m;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4u);
    return f;
}

std::string cryptomatte_hash_hex7(const std::string& layer_name) {
    uint32_t h = cryptomatte_murmurhash3_32(layer_name.data(), layer_name.size(), 0u);
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%07x", h & 0x0FFFFFFFu);
    return std::string(buf);
}

ExrPart build_cryptomatte_part(const std::string& layer_name,
                               uint32_t width,
                               uint32_t height,
                               const uint64_t* pixel_asset_id,
                               const std::map<uint64_t, std::string>& id_to_name) {
    ExrPart part{};
    part.name = layer_name;
    part.width = width;
    part.height = height;
    const size_t npix = static_cast<size_t>(width) * static_cast<size_t>(height);

    // Precompute MurmurHash3_32 float ID for every observed asset ID + build JSON manifest
    std::map<uint64_t, float> id_to_f32;
    std::ostringstream manifest;
    manifest << "{";
    bool first = true;
    for (const auto& kv : id_to_name) {
        if (kv.first == 0u) continue;
        const std::string& label = kv.second;
        uint32_t h = cryptomatte_murmurhash3_32(label.data(), label.size(), 0u);
        id_to_f32[kv.first] = cryptomatte_hash_to_float(h);
        if (!first) manifest << ",";
        first = false;
        char hex8[16];
        std::snprintf(hex8, sizeof(hex8), "%08x", h);
        manifest << "\"" << json_escape(label) << "\":\"" << hex8 << "\"";
    }
    manifest << "}";

    // Rank 00 channels: R = id0 (float32), G = cov0 (1.0f for covered else 0.0f), B = id1 (0.0f), A = cov1 (0.0f)
    std::vector<float> ch_r(npix, 0.0f), ch_g(npix, 0.0f), ch_b(npix, 0.0f), ch_a(npix, 0.0f);
    if (pixel_asset_id) {
        for (size_t i = 0; i < npix; ++i) {
            uint64_t aid = pixel_asset_id[i];
            if (aid == 0u) continue;
            auto it = id_to_f32.find(aid);
            if (it != id_to_f32.end()) {
                ch_r[i] = it->second;
            } else {
                uint32_t h = cryptomatte_murmurhash3_32(&aid, sizeof(aid), 0u);
                ch_r[i] = cryptomatte_hash_to_float(h);
            }
            ch_g[i] = 1.0f;
        }
    }

    auto make_f32_ch = [&](const std::string& ch_name, const std::vector<float>& src) {
        ExrChannel c{};
        c.name = ch_name;
        c.type = ExrPixelType::FLOAT;
        c.data.resize(npix * 4u);
        std::memcpy(c.data.data(), src.data(), npix * 4u);
        return c;
    };

    const std::string pfx = layer_name + "00.";
    part.channels.push_back(make_f32_ch(pfx + "A", ch_a));
    part.channels.push_back(make_f32_ch(pfx + "B", ch_b));
    part.channels.push_back(make_f32_ch(pfx + "G", ch_g));
    part.channels.push_back(make_f32_ch(pfx + "R", ch_r));

    const std::string h7 = cryptomatte_hash_hex7(layer_name);
    part.string_attrs["cryptomatte/" + h7 + "/name"]       = layer_name;
    part.string_attrs["cryptomatte/" + h7 + "/hash"]       = "MurmurHash3_32";
    part.string_attrs["cryptomatte/" + h7 + "/conversion"] = "uint32_to_float32";
    part.string_attrs["cryptomatte/" + h7 + "/manifest"]   = manifest.str();
    return part;
}

bool encode_exr_multipart(const std::vector<ExrPart>& parts,
                          std::vector<uint8_t>& out_bytes,
                          std::string* err_out) {
    out_bytes.clear();
    if (parts.empty()) {
        if (err_out) *err_out = "encode_exr_multipart: zero parts";
        return false;
    }

    // Validate all parts & sort channels lexicographically (EXR spec requirement!)
    struct SortedPart {
        const ExrPart* src = nullptr;
        std::vector<const ExrChannel*> chans;
        size_t row_bytes = 0u;
    };
    std::vector<SortedPart> sparts;
    sparts.reserve(parts.size());
    for (size_t pi = 0; pi < parts.size(); ++pi) {
        const ExrPart& p = parts[pi];
        if (p.name.empty() || p.width == 0u || p.height == 0u || p.channels.empty()) {
            if (err_out) *err_out = "encode_exr_multipart: invalid empty part at index " + std::to_string(pi);
            return false;
        }
        SortedPart sp{};
        sp.src = &p;
        for (const auto& c : p.channels) {
            const size_t expect = static_cast<size_t>(p.width) * static_cast<size_t>(p.height) * pixel_type_bytes(c.type);
            if (c.name.empty() || c.data.size() != expect) {
                if (err_out) *err_out = "encode_exr_multipart: channel '" + c.name + "' size mismatch";
                return false;
            }
            sp.chans.push_back(&c);
            sp.row_bytes += static_cast<size_t>(p.width) * pixel_type_bytes(c.type);
        }
        std::sort(sp.chans.begin(), sp.chans.end(),
                  [](const ExrChannel* a, const ExrChannel* b) { return a->name < b->name; });
        sparts.push_back(std::move(sp));
    }

    // 1. Magic (4B) + Version/Flags (4B): version 2 | multi-part bit (0x1000) | long-names bit (0x400)
    push_u32(out_bytes, 20000630u); // 0x01312f76
    push_u32(out_bytes, 2u | 0x1000u | 0x400u);

    // 2. Per-part headers, each terminated by 0x00, followed by final empty header 0x00
    for (const auto& sp : sparts) {
        const ExrPart& p = *sp.src;
        // channels attribute (chlist)
        std::vector<uint8_t> chlist;
        for (const ExrChannel* c : sp.chans) {
            push_cstr(chlist, c->name);
            push_i32(chlist, static_cast<int32_t>(c->type));
            push_u8(chlist, 0u); // pLinear
            push_u8(chlist, 0u); push_u8(chlist, 0u); push_u8(chlist, 0u); // reserved
            push_i32(chlist, 1); // xSampling
            push_i32(chlist, 1); // ySampling
        }
        push_u8(chlist, 0u); // end of chlist
        push_attr(out_bytes, "channels", "chlist", chlist);
        push_attr_i32(out_bytes, "chunkCount", static_cast<int32_t>(p.height));
        push_attr_u8(out_bytes, "compression", "compression", 0u); // NO_COMPRESSION
        push_attr_box2i(out_bytes, "dataWindow", 0, 0, static_cast<int32_t>(p.width) - 1, static_cast<int32_t>(p.height) - 1);
        push_attr_box2i(out_bytes, "displayWindow", 0, 0, static_cast<int32_t>(p.width) - 1, static_cast<int32_t>(p.height) - 1);
        push_attr_u8(out_bytes, "lineOrder", "lineOrder", 0u); // INCREASING_Y
        push_attr_str(out_bytes, "name", p.name);
        push_attr_f32(out_bytes, "pixelAspectRatio", 1.0f);
        push_attr_v2f(out_bytes, "screenWindowCenter", 0.0f, 0.0f);
        push_attr_f32(out_bytes, "screenWindowWidth", 1.0f);
        push_attr_str(out_bytes, "type", "scanlineimage");
        for (const auto& kv : p.string_attrs) {
            push_attr_str(out_bytes, kv.first, kv.second);
        }
        push_u8(out_bytes, 0u); // end of part header
    }
    push_u8(out_bytes, 0u); // end of all headers (multi-part terminator)

    // 3. Reserve chunk offset tables (one u64 per scanline per part)
    std::vector<size_t> offset_table_pos(sparts.size(), 0u);
    for (size_t pi = 0; pi < sparts.size(); ++pi) {
        offset_table_pos[pi] = out_bytes.size();
        out_bytes.resize(out_bytes.size() + static_cast<size_t>(sparts[pi].src->height) * 8u, 0u);
    }

    // 4. Write scanline chunks (multi-part chunk header: i32 part_number, i32 y, i32 pixel_data_size)
    for (size_t pi = 0; pi < sparts.size(); ++pi) {
        const auto& sp = sparts[pi];
        const ExrPart& p = *sp.src;
        for (uint32_t y = 0u; y < p.height; ++y) {
            const uint64_t chunk_off = static_cast<uint64_t>(out_bytes.size());
            std::memcpy(out_bytes.data() + offset_table_pos[pi] + static_cast<size_t>(y) * 8u, &chunk_off, 8u);
            push_i32(out_bytes, static_cast<int32_t>(pi));
            push_i32(out_bytes, static_cast<int32_t>(y));
            push_i32(out_bytes, static_cast<int32_t>(sp.row_bytes));
            for (const ExrChannel* c : sp.chans) {
                const size_t bps = pixel_type_bytes(c->type);
                const size_t line_bytes = static_cast<size_t>(p.width) * bps;
                const uint8_t* src = c->data.data() + static_cast<size_t>(y) * line_bytes;
                out_bytes.insert(out_bytes.end(), src, src + line_bytes);
            }
        }
    }
    return true;
}

bool verify_exr_multipart(const uint8_t* data, size_t len, ExrVerifyInfo& out) {
    out = ExrVerifyInfo{};
    if (!data || len < 16u) {
        out.error_message = "EXR buffer too small";
        return false;
    }
    size_t pos = 0u;
    auto rd_u32 = [&](uint32_t& v) -> bool {
        if (pos + 4u > len) return false;
        std::memcpy(&v, data + pos, 4u); pos += 4u; return true;
    };
    auto rd_i32 = [&](int32_t& v) -> bool {
        if (pos + 4u > len) return false;
        std::memcpy(&v, data + pos, 4u); pos += 4u; return true;
    };
    auto rd_u64 = [&](uint64_t& v) -> bool {
        if (pos + 8u > len) return false;
        std::memcpy(&v, data + pos, 8u); pos += 8u; return true;
    };
    auto rd_cstr = [&](std::string& s) -> bool {
        s.clear();
        while (pos < len) {
            uint8_t ch = data[pos++];
            if (ch == 0u) return true;
            s.push_back(static_cast<char>(ch));
        }
        return false;
    };

    uint32_t magic = 0u, ver_field = 0u;
    if (!rd_u32(magic) || !rd_u32(ver_field) || magic != 20000630u) {
        out.error_message = "bad OpenEXR magic";
        return false;
    }
    out.version = ver_field & 0xFFu;
    out.is_multipart = (ver_field & 0x1000u) != 0u;
    if (out.version != 2u || !out.is_multipart) {
        out.error_message = "expected OpenEXR v2 multi-part file";
        return false;
    }

    std::vector<uint32_t> chunk_counts;
    while (pos < len) {
        if (data[pos] == 0u) { pos++; break; } // end of multi-part headers
        std::string pname;
        uint32_t pw = 0u, ph = 0u, nch = 0u, ccnt = 0u;
        while (pos < len) {
            if (data[pos] == 0u) { pos++; break; }
            std::string aname, atype;
            int32_t asz = 0;
            if (!rd_cstr(aname) || !rd_cstr(atype) || !rd_i32(asz) || asz < 0 || pos + static_cast<size_t>(asz) > len) {
                out.error_message = "corrupt EXR attribute";
                return false;
            }
            const size_t astart = pos;
            if (aname == "name" && atype == "string") {
                pname.assign(reinterpret_cast<const char*>(data + astart), static_cast<size_t>(asz));
            } else if (atype == "string") {
                out.all_string_attrs[aname] = std::string(reinterpret_cast<const char*>(data + astart), static_cast<size_t>(asz));
            } else if (aname == "dataWindow" && atype == "box2i" && asz == 16) {
                int32_t b[4]; std::memcpy(b, data + astart, 16);
                if (b[2] >= b[0] && b[3] >= b[1]) {
                    pw = static_cast<uint32_t>(b[2] - b[0] + 1);
                    ph = static_cast<uint32_t>(b[3] - b[1] + 1);
                }
            } else if (aname == "chunkCount" && atype == "int" && asz == 4) {
                int32_t c = 0; std::memcpy(&c, data + astart, 4);
                if (c > 0) ccnt = static_cast<uint32_t>(c);
            } else if (aname == "channels" && atype == "chlist") {
                size_t cp = astart;
                while (cp < astart + static_cast<size_t>(asz) && data[cp] != 0u) {
                    while (cp < astart + static_cast<size_t>(asz) && data[cp] != 0u) cp++;
                    if (cp >= astart + static_cast<size_t>(asz)) { out.error_message = "truncated chlist"; return false; }
                    cp++; // NUL
                    if (cp + 16u > astart + static_cast<size_t>(asz)) { out.error_message = "truncated chlist entry"; return false; }
                    cp += 16u;
                    nch++;
                }
            }
            pos = astart + static_cast<size_t>(asz);
        }
        if (pname.empty() || pw == 0u || ph == 0u || nch == 0u) {
            out.error_message = "incomplete EXR part header";
            return false;
        }
        out.part_names.push_back(pname);
        out.part_widths.push_back(pw);
        out.part_heights.push_back(ph);
        out.part_channel_counts.push_back(nch);
        chunk_counts.push_back(ccnt ? ccnt : ph);
    }

    if (out.part_names.empty()) {
        out.error_message = "zero parts in EXR";
        return false;
    }

    // Verify every chunk offset table entry points to a valid in-bounds chunk with matching part_number!
    for (size_t pi = 0; pi < chunk_counts.size(); ++pi) {
        for (uint32_t ci = 0; ci < chunk_counts[pi]; ++ci) {
            uint64_t off = 0u;
            if (!rd_u64(off)) { out.error_message = "truncated EXR chunk offset table"; return false; }
            if (off + 12u > len) { out.error_message = "EXR chunk offset out of bounds"; return false; }
            int32_t pnum = -1, y = 0, dsz = -1;
            std::memcpy(&pnum, data + off + 0u, 4u);
            std::memcpy(&y,    data + off + 4u, 4u);
            std::memcpy(&dsz,  data + off + 8u, 4u);
            if (pnum != static_cast<int32_t>(pi) || dsz < 0 || off + 12u + static_cast<size_t>(dsz) > len) {
                out.error_message = "corrupt EXR chunk header or payload bounds";
                return false;
            }
        }
    }
    out.valid = true;
    return true;
}

} // namespace smrast::tap
