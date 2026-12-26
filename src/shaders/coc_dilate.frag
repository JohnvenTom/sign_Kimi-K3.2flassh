#version 430 core
in vec2 v_uv;
out vec4 outCol;
uniform sampler2D uScene;
uniform vec2 uSceneTexel;
uniform int uFirst;
uniform float uMaxBlur;
uniform float uFocusDist;
uniform float uFNumber;
uniform float uMagnify;
uniform float uPxScale;

float cocMag(float z) {
    float zc = max(z, 0.11);
    float fM = 0.055;
    float cs = (fM * fM * abs(zc - uFocusDist)) / (uFNumber * max(uFocusDist - fM, 0.06) * zc);
    return min(cs * uPxScale * uMagnify, uMaxBlur);
}

void main() {
    float m = 0.0;
    for (int i = -8; i <= 8; i++) {
        vec2 uv = uFirst == 1 ? v_uv + vec2(float(i) * 8.0 * uSceneTexel.x, 0.0)
                              : v_uv + vec2(0.0, float(i) * 8.0 * uSceneTexel.y);
        m = max(m, cocMag(textureLod(uScene, uv, 0.0).a));
    }
    outCol = vec4(min(m, uMaxBlur), 0.0, 0.0, 1.0);
}
