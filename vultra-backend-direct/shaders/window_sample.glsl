// SPDX-License-Identifier: GPL-3.0-or-later
layout(set=0,binding=12) uniform sampler2D chroma_plane;

// The remote video transport negotiates SDR BT.709, narrow range, MPEG-2
// chroma siting. Each optical ray reconstructs its own sample in this pass.
vec4 window_sample(vec2 uv, vec2 dx, vec2 dy, int flags) {
    vec4 pixel = textureGrad(source, uv, dx, dy);
    if ((flags & 8) == 0) return pixel;
    float y = (255.0 * pixel.r - 16.0) / 219.0;
    vec2 chroma_uv = uv + vec2(0.5 / float(textureSize(source, 0).x), 0.0);
    vec2 cbcr = (255.0 * textureGrad(chroma_plane, chroma_uv, dx, dy).rg - 128.0) / 224.0;
    vec3 rgb = clamp(vec3(y + 1.5748 * cbcr.y,
                          y - 0.187324 * cbcr.x - 0.468124 * cbcr.y,
                          y + 1.8556 * cbcr.x), 0.0, 1.0);
    vec3 linear = mix(pow((rgb + 0.099)/1.099, vec3(1.0/0.45)),
                      rgb/4.5, lessThan(rgb, vec3(0.081)));
    return vec4(linear, 1.0);
}
