#version 450
layout(set = 0, binding = 0) uniform sampler2DMSArray srcTex;
layout(push_constant) uniform PC { int layer; int sampleIdx; } pc;
void main() {
    gl_FragDepth = texelFetch(srcTex, ivec3(ivec2(gl_FragCoord.xy), pc.layer), pc.sampleIdx).r;
}
