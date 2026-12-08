#!/usr/bin/env python3
"""
Compute exact Vulkan capability intersection across N probed devices:
  RTX_NATIVE_HW ∩ RTX_SMRAST(f65eedd) ∩ H20_SMRAST(f65eedd)
Outputs a clean key=value profile parsed by VK_LAYER_SMRAST_cap_intersect.
"""
import json, sys

MIN_LIMITS = [
    "maxImageDimension1D", "maxImageDimension2D", "maxImageDimension3D",
    "maxImageDimensionCube", "maxImageArrayLayers", "maxTexelBufferElements",
    "maxUniformBufferRange", "maxStorageBufferRange", "maxPushConstantsSize",
    "maxMemoryAllocationCount", "maxSamplerAllocationCount", "maxBoundDescriptorSets",
    "maxPerStageDescriptorSamplers", "maxPerStageDescriptorUniformBuffers",
    "maxPerStageDescriptorStorageBuffers", "maxPerStageDescriptorSampledImages",
    "maxPerStageDescriptorStorageImages", "maxPerStageDescriptorInputAttachments",
    "maxPerStageResources", "maxDescriptorSetSamplers",
    "maxDescriptorSetUniformBuffers", "maxDescriptorSetUniformBuffersDynamic",
    "maxDescriptorSetStorageBuffers", "maxDescriptorSetStorageBuffersDynamic",
    "maxDescriptorSetSampledImages", "maxDescriptorSetStorageImages",
    "maxDescriptorSetInputAttachments", "maxVertexInputAttributes",
    "maxVertexInputBindings", "maxVertexInputAttributeOffset",
    "maxVertexInputBindingStride", "maxVertexOutputComponents",
    "maxComputeSharedMemorySize", "maxComputeWorkGroupInvocations",
    "maxFramebufferWidth", "maxFramebufferHeight", "maxFramebufferLayers",
    "maxColorAttachments",
]
MASK_LIMITS = [
    "framebufferColorSampleCounts", "framebufferDepthSampleCounts",
    "framebufferStencilSampleCounts", "framebufferNoAttachmentsSampleCounts",
    "sampledImageColorSampleCounts", "sampledImageIntegerSampleCounts",
    "sampledImageDepthSampleCounts", "sampledImageStencilSampleCounts",
    "storageImageSampleCounts",
]
MAX_LIMITS = [
    "minTexelBufferOffsetAlignment", "minUniformBufferOffsetAlignment",
    "minStorageBufferOffsetAlignment", "minMemoryMapAlignment",
    "optimalBufferCopyOffsetAlignment", "optimalBufferCopyRowPitchAlignment",
    "nonCoherentAtomSize",
]

def main():
    if len(sys.argv) < 4:
        print("Usage: intersect_caps.py <out_profile.txt> <probe1.json> <probe2.json> [probe3.json ...]")
        sys.exit(1)
    out_path = sys.argv[1]
    probes = [json.load(open(p)) for p in sys.argv[2:]]

    api_ver = min(p["apiVersion"] for p in probes)
    q0_flags = probes[0]["queueFamilies"][0]["flags"]
    q0_count = probes[0]["queueFamilies"][0]["count"]
    for p in probes[1:]:
        q0_flags &= p["queueFamilies"][0]["flags"]
        q0_count = min(q0_count, p["queueFamilies"][0]["count"])

    # Extensions: exact set intersection with min(specVersion)
    common_ext_names = set(probes[0]["extensions"].keys())
    for p in probes[1:]:
        common_ext_names &= set(p["extensions"].keys())
    common_exts = {
        k: min(p["extensions"][k] for p in probes)
        for k in sorted(common_ext_names)
    }

    # Core features: bitwise AND
    n_cf = len(probes[0]["coreFeatures"])
    core_feats = [1] * n_cf
    for i in range(n_cf):
        v = 1
        for p in probes:
            v = 1 if (v and p["coreFeatures"][i]) else 0
        core_feats[i] = v

    # Feature structs: bitwise AND per sType across all probes
    fstructs = {}
    for st, entry in probes[0]["featureStructs"].items():
        nw = len(entry["words"])
        words = []
        for i in range(nw):
            v = 1
            for p in probes:
                pw = p["featureStructs"][st]["words"]
                v = 1 if (v and (i < len(pw) and pw[i])) else 0
            words.append(v)
        fstructs[int(st)] = (entry["name"], words)

    # Limits
    limits = {}
    for k in MIN_LIMITS:
        limits[k] = min(p["limits"][k] for p in probes)
    for k in MASK_LIMITS:
        v = probes[0]["limits"][k]
        for p in probes[1:]:
            v &= p["limits"][k]
        limits[k] = v
    for k in MAX_LIMITS:
        limits[k] = max(p["limits"][k] for p in probes)
    for k in ["maxComputeWorkGroupCount", "maxComputeWorkGroupSize"]:
        limits[k] = [min(p["limits"][k][i] for p in probes) for i in range(3)]

    # Subgroup / v12 / robust2 / rt
    sg_size = min(p["subgroup"]["size"] for p in probes)
    sg_stages = probes[0]["subgroup"]["stages"]
    sg_ops = probes[0]["subgroup"]["ops"]
    sg_quad = probes[0]["subgroup"]["quadAll"]
    for p in probes[1:]:
        sg_stages &= p["subgroup"]["stages"]
        sg_ops &= p["subgroup"]["ops"]
        sg_quad = 1 if (sg_quad and p["subgroup"]["quadAll"]) else 0

    v12p = {
        k: min(p["v12Props"][k] for p in probes)
        for k in probes[0]["v12Props"].keys()
    }
    r2_sb = max(p["robust2Props"]["storageBufAlign"] for p in probes)
    r2_ub = max(p["robust2Props"]["uniformBufAlign"] for p in probes)
    rt_max_rec = min(p["rtProps"]["maxRecursion"] for p in probes if p["rtProps"]["maxRecursion"] > 0) if any(p["rtProps"]["maxRecursion"] > 0 for p in probes) else 1
    rt_min_scratch = max(p["rtProps"]["minScratchAlign"] for p in probes)

    with open(out_path, "w") as f:
        f.write(f"# Auto-generated SmRast Capability Intersection Profile\n")
        for idx, p in enumerate(probes):
            av = p["apiVersion"]
            f.write(f"# Probe[{idx}]: {p['deviceName']} API={av>>22}.{(av>>12)&0x3ff}.{av&0xfff} exts={len(p['extensions'])}\n")
        f.write(f"API_VERSION {api_ver}\n")
        f.write(f"Q0_FLAGS {q0_flags}\n")
        f.write(f"Q0_COUNT {q0_count}\n")
        f.write(f"SUBGROUP {sg_size} {sg_stages} {sg_ops} {sg_quad}\n")
        f.write(f"ROBUST2 {r2_sb} {r2_ub}\n")
        f.write(f"RT_PROPS {rt_max_rec} {rt_min_scratch}\n")
        for k, v in v12p.items():
            f.write(f"V12P {k} {v}\n")
        for k, v in limits.items():
            if isinstance(v, list):
                f.write(f"LIMIT3 {k} {v[0]} {v[1]} {v[2]}\n")
            else:
                f.write(f"LIMIT {k} {v}\n")
        f.write("CORE_FEATURES " + " ".join(str(x) for x in core_feats) + "\n")
        for st in sorted(fstructs.keys()):
            name, words = fstructs[st]
            f.write(f"FSTRUCT {st} {name} " + " ".join(str(x) for x in words) + "\n")
        for ext, ver in common_exts.items():
            f.write(f"EXT {ext} {ver}\n")

    # Print concise audit summary
    dropped = sorted(set(probes[0]["extensions"].keys()) - common_ext_names)
    print(f"=== CAPABILITY INTERSECTION SUMMARY ===")
    for idx, p in enumerate(probes):
        av = p["apiVersion"]
        print(f"  Input[{idx}]: {p['deviceName']} | API {av>>22}.{(av>>12)&0x3ff}.{av&0xfff} | {len(p['extensions'])} exts")
    print(f"  Output  : API {api_ver>>22}.{(api_ver>>12)&0x3ff}.{api_ver&0xfff} | Q0 flags=0x{q0_flags:x} count={q0_count} | {len(common_exts)} exts (dropped {len(dropped)} RTX-only exts)")
    key_dropped = [e for e in dropped if any(k in e for k in ["descriptor_buffer", "graphics_pipeline_library", "shader_object", "extended_dynamic_state3", "raw_access", "device_generated", "mesh_shader_nv", "shader_module_identifier"])]
    print(f"  Key dropped exts ({len(key_dropped)}): {', '.join(key_dropped)}")
    key_kept = [e for e in common_exts if any(k in e for k in ["acceleration_structure", "ray_query", "ray_tracing", "mesh_shader", "fragment_shading_rate", "barycentric", "interlock", "sample_locations", "depth_bias_control", "opacity_micromap", "cooperative_matrix", "maintenance5", "maintenance6"])]
    print(f"  Key Bucket-A kept exts ({len(key_kept)}): {', '.join(key_kept)}")
    print(f"  Wrote profile: {out_path}")

if __name__ == "__main__":
    main()
