// SPDX-License-Identifier: GPL-3.0-or-later
#version 450
layout(set=0,binding=1) uniform sampler2D history;
layout(location=0) out vec4 colour;
void main() {
    colour=vec4(texelFetch(history,ivec2(gl_FragCoord.xy),0).rgb,1.);
}
