// SPDX-License-Identifier: GPL-3.0-or-later
// Wayland associates its sRGB code values with alpha before storing UNORM.
// Undo that association before linearization, then composite in linear light.
float premult_channel(float value, float alpha, int material_flags) {
    if ((material_flags & 4) == 0) return value;
    if (alpha == 0.0) return 0.0;
    // Fully covered texels are already straight sRGB codes.
    float straight = alpha == 1.0 ? value : clamp(value/alpha,0.0,1.0);
    float linear = straight <= 0.04045 ? straight/12.92 : pow((straight+0.055)/1.055,2.4);
    return linear*alpha;
}
