#version 430 core
in vec2 v_uv;
out vec4 outCol;

uniform sampler2D uScene;
uniform sampler2D uCocDil;
uniform vec2 uRes;
uniform float uMaxBlur;
uniform float uFNumber;
uniform float uFocusDist;
uniform float uMagnify;
uniform int uMaxTaps;

const float GOLDEN = 2.399963229728653;
const float PI = 3.14159265359;

float ign(vec2 px) {
    return fract(52.9829189 * fract(dot(px, vec2(0.06711056, 0.00583715))));
}

float cocMag(float z) {
    float zc = clamp(z, 0.11, 8000.0);
    float fM = 0.055;
    float cs = (fM * fM * abs(zc - uFocusDist)) / (uFNumber * max(uFocusDist - fM, 0.06) * zc);
    return min(cs * (uRes.x / 0.036) * uMagnify, uMaxBlur);
}

vec3 cleanCol(vec3 c) {
    if (any(isnan(c)) || any(isinf(c))) return vec3(0.0);
    return clamp(c, vec3(0.0), vec3(60000.0));
}

void main() {
    float z0 = textureLod(uScene, v_uv, 0.0).a;
    float ac0 = cocMag(z0);
    float dil = texture(uCocDil, v_uv).r;
    float R = min(max(ac0, dil + 1.0), uMaxBlur);

    vec3 col0 = cleanCol(textureLod(uScene, v_uv, 0.0).rgb);
    if (R < 1.15) {
        vec2 px = 1.0 / uRes;
        vec3 sum = col0 * 0.4;
        sum += cleanCol(textureLod(uScene, v_uv + vec2(0.55, 0.2) * px, 0.0).rgb) * 0.15;
        sum += cleanCol(textureLod(uScene, v_uv + vec2(-0.55, -0.2) * px, 0.0).rgb) * 0.15;
        sum += cleanCol(textureLod(uScene, v_uv + vec2(0.2, -0.55) * px, 0.0).rgb) * 0.15;
        sum += cleanCol(textureLod(uScene, v_uv + vec2(-0.2, 0.55) * px, 0.0).rgb) * 0.15;
        outCol = vec4(sum, 1.0);
        return;
    }

    vec2 ndc = v_uv * 2.0 - 1.0;
    float edgeR2 = dot(ndc, ndc);
    float catEye = 1.0 - 0.24 * clamp(edgeR2 * 0.55, 0.0, 1.0);
    float bladeMix = clamp((uFNumber - 2.8) / 13.2, 0.12, 0.85);
    float cosBlade = cos(PI / 9.0);

    float rot = ign(gl_FragCoord.xy) * 2.0 * PI;
    int N = int(clamp(20.0 + R * 1.45, 24.0, float(uMaxTaps)));

    vec3 acc = col0;
    float wSum = 1.0;
    for (int i = 0; i < 160; i++) {
        if (i >= N) break;
        float fi = float(i) + 0.5;
        float rNorm = sqrt(fi / float(N));
        float ang = fi * GOLDEN + rot;
        float rPx = R * rNorm;

        vec2 dir = vec2(cos(ang), sin(ang));
        vec2 dirCat = normalize(dir * mix(vec2(1.0), vec2(0.86, 1.0), clamp(edgeR2 * 0.4, 0.0, 1.0)));
        vec2 off = dirCat * rPx;
        vec2 uvS = v_uv + off / uRes;

        vec4 s0 = textureLod(uScene, uvS, 0.0);
        float cs = cocMag(s0.a);
        float zs = clamp(s0.a, 0.11, 8000.0);
        vec3 cS = cleanCol(textureLod(uScene, uvS, clamp(log2(max(rPx, 1.0)) * 0.32, 0.0, 1.4)).rgb);

        float csEff = max(cs, 0.75) * catEye;
        float localAng = mod(ang - rot, 2.0 * PI / 9.0) - PI / 9.0;
        float polyR = mix(1.0, cosBlade / cos(localAng), bladeMix);
        float rDisc = csEff * polyR;

        float cov = clamp((rDisc - rPx) * 0.55 + 0.5, 0.0, 1.0);
        if (cov <= 0.001) continue;

        float w = cov;
        if (zs > z0 + 0.008) {
            float centerAllow = clamp((ac0 * 1.08 - rPx) * 0.5 + 0.5, 0.0, 1.0);
            w *= centerAllow;
        }
        if (w <= 0.0005) continue;

        float lum = dot(cS, vec3(0.2126, 0.7152, 0.0722));
        float hw = 1.0 + 0.65 * smoothstep(1.5, 20.0, lum);
        acc += cS * w * hw;
        wSum += w * hw;
    }

    outCol = vec4(cleanCol(acc / max(wSum, 1e-5)), 1.0);
}
