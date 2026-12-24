#version 450
layout(set = 0, binding = 0) uniform usampler2DArray srcTex;
layout(push_constant) uniform PC { int baseSlice; int bit; } pc;
void main() {
    uint v = texelFetch(srcTex, ivec3(ivec2(gl_FragCoord.xy), pc.baseSlice + gl_SampleID), 0).r;
    if ((v & (1u << uint(pc.bit))) == 0u) discard;
}
