#version 450
layout(location = 0) in vec3 inPos;
layout(push_constant) uniform PC { vec4 ofs_scale; } pc;
void main() {
    gl_Position = vec4(inPos.xy * pc.ofs_scale.z + pc.ofs_scale.xy, inPos.z, 1.0);
}
