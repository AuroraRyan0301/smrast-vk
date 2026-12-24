#version 450
layout(set = 0, binding = 0) uniform isampler2DArray srcTex;
layout(push_constant) uniform PC { int baseSlice; int aux; } pc;
layout(location = 0) out ivec4 outColor;
void main() {
    outColor = texelFetch(srcTex, ivec3(ivec2(gl_FragCoord.xy), pc.baseSlice + gl_SampleID), 0);
}
