// 共享 GLSL 物理库（由 scene_renderer.py 注入到 env.frag / objects.frag 头部）
in vec2 v_uv;
layout(location = 0) out vec4 outColor;

uniform vec2 uRes;
uniform float uTime;
uniform float uMagnify;
uniform vec2 uMagCenter;
uniform float uFocusDist;
uniform float uFNumber;
uniform float uTanHX;
uniform float uTanHY;
uniform float uMaxBlurPx;

uniform vec3 uCamPos;
uniform vec3 uCamFwd;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uSunDir;

uniform float uWindAmp;
uniform float uGust;
uniform float uRain;
uniform float uSkyDark;
uniform float uShaft;

// 非恒定循环上界（防止驱动暴力展开导致代码/寄存器爆炸）
uniform int uCloudSteps;
uniform int uSandSteps;
uniform int uWaveSteps;
uniform int uStackSteps;
uniform int uDdaSteps;
uniform int uYMarchSteps;
uniform int uPetSteps;

const float PI = 3.14159265359;
const float SEA_Y = -1.60;
const float YCELL = 0.17;

float spow(float x, float y) { return pow(max(x, 1e-7), y); }
vec3 safeNorm(vec3 v) { return v * inversesqrt(max(dot(v, v), 1e-24)); }
vec2 safeNorm2(vec2 v) { return v * inversesqrt(max(dot(v, v), 1e-24)); }

// 自定义 smoothstep：支持正反向边界，行为完全确定（不使用 GLSL 未定义反向 smoothstep）
float sstep(float a, float b, float x) {
    float t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
vec2 hash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}
float hash13(vec3 p3) {
    p3 = fract(p3 * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}
float noise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float a = hash12(i);
    float b = hash12(i + vec2(1.0, 0.0));
    float c = hash12(i + vec2(0.0, 1.0));
    float d = hash12(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
float noise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float n000 = hash13(i);
    float n100 = hash13(i + vec3(1, 0, 0));
    float n010 = hash13(i + vec3(0, 1, 0));
    float n110 = hash13(i + vec3(1, 1, 0));
    float n001 = hash13(i + vec3(0, 0, 1));
    float n101 = hash13(i + vec3(1, 0, 1));
    float n011 = hash13(i + vec3(0, 1, 1));
    float n111 = hash13(i + vec3(1, 1, 1));
    return mix(mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
               mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y), u.z);
}
float fbm2(vec2 p) {
    float s = 0.0, a = 0.5;
    mat2 rot = mat2(0.8, -0.6, 0.6, 0.8);
    for (int i = 0; i < 4; i++) {
        s += a * noise2(p);
        p = rot * p * 2.03 + vec2(11.7, 5.3);
        a *= 0.5;
    }
    return s;
}
float fbm2_3oct(vec2 p) {
    float s = 0.0, a = 0.5;
    mat2 rot = mat2(0.8, -0.6, 0.6, 0.8);
    for (int i = 0; i < 3; i++) {
        s += a * noise2(p);
        p = rot * p * 2.03 + vec2(11.7, 5.3);
        a *= 0.5;
    }
    return s / 0.875;
}
float ign(vec2 px) {
    return fract(52.9829189 * fract(dot(px, vec2(0.06711056, 0.00583715))));
}
float wrapPi(float a) { return mod(a + PI, 2.0 * PI) - PI; }
float bandAtten(float wavelength, float fw) {
    return sstep(wavelength * 0.85, wavelength * 0.30, fw);
}
vec2 raySphereT(vec3 ro, vec3 rd, vec3 c, float r) {
    vec3 oc = ro - c;
    float b = dot(oc, rd);
    float cc = dot(oc, oc) - r * r;
    float h = b * b - cc;
    if (h < 0.0) return vec2(-1.0, -1.0);
    h = sqrt(h);
    return vec2(-b - h, -b + h);
}
vec2 rayBoxT(vec3 ro, vec3 rd, vec3 bmin, vec3 bmax) {
    vec3 invRd = sign(rd) / max(abs(rd), vec3(1e-6));
    vec3 a = (bmin - ro) * invRd;
    vec3 b = (bmax - ro) * invRd;
    vec3 mn = min(a, b);
    vec3 mx = max(a, b);
    float t0 = max(max(mn.x, mn.y), mn.z);
    float t1 = min(min(mx.x, mx.y), mx.z);
    return t1 >= max(t0, 0.0) ? vec2(t0, t1) : vec2(-1.0, -1.0);
}

// ---------------------------------------------------------------------------
// 地形与黄花分布（宏观高度与 Python sand_height 一致）
// ---------------------------------------------------------------------------
float sandHeightMacro(float x, float z) {
    float slope = -0.043 * max(0.0, z - 7.0);
    float dune = 0.055 * sin(x * 0.31 + 0.4) * cos(z * 0.23 - 0.2);
    return slope + dune;
}
float sandHeight(vec2 xz, float fw) {
    float h = sandHeightMacro(xz.x, xz.y);
    float ripple = 0.0030 * sin(xz.x * 21.0 + 2.2 * sin(xz.y * 4.5)) * bandAtten(0.32, fw);
    float micro = (noise2(xz * 38.0) - 0.5) * 0.0016 * bandAtten(0.026, fw);
    return h + ripple + micro;
}
float yellowPatch(float x, float z) {
    if (z < 0.07 || z > 34.0) return 0.0;
    float n = noise2(vec2(x * 0.22 + 3.1, z * 0.19 - 1.4));
    float n2 = noise2(vec2(x * 0.7, z * 0.6));
    // 紧贴主水滴后方的黄花带（供折射成像）与左侧花海坡地
    float corridor = exp(-x * x * 0.22) * sstep(0.06, 0.22, z) * sstep(9.0, 3.5, z) * 0.72;
    float leftBias = sstep(3.0, -5.0, x) * 0.20;
    float m = n * 0.68 + n2 * 0.32 + corridor + leftBias - 0.31;
    return sstep(-0.01, 0.13, m) * sstep(34.0, 28.0, z);
}

// ---------------------------------------------------------------------------
// 天空大气散射 + Mie 前向散射 + FBM 体积云
// ---------------------------------------------------------------------------
float hgPhase(float cosT, float g) {
    float g2 = g * g;
    float d = max(1.0 + g2 - 2.0 * g * cosT, 1e-4);
    return (1.0 - g2) / (4.0 * PI * d * sqrt(d));
}
vec3 sunLightColor() {
    float storm = mix(1.0, 0.42, uSkyDark);
    return vec3(4.4, 2.3, 1.0) * storm * (1.0 + 0.25 * uShaft);
}
float cloudMap(vec3 p, bool detail) {
    float hFrac = (p.y - 135.0) / 230.0;
    if (hFrac < 0.0 || hFrac > 1.0) return 0.0;
    vec2 wind = vec2(uTime * 0.9, uTime * 0.35);
    vec2 q = (p.xz + wind) * 0.0024;
    float base = fbm2_3oct(q);
    float cov = mix(0.45, 0.60, uSkyDark);
    float shape = base - (1.0 - cov) * 0.62 - 0.10;
    if (shape <= 0.0 && !detail) return 0.0;
    float prof = sstep(0.0, 0.22, hFrac) * sstep(1.0, 0.60, hFrac);
    float d = shape * prof;
    if (detail && d > 0.002) {
        float ero = noise3(p * 0.028 + vec3(wind.x * 0.02, 0.0, 0.0));
        d -= (1.0 - ero) * 0.026 * (1.0 - prof * 0.5);
    }
    return max(d, 0.0);
}
vec3 skyBase(vec3 rd) {
    float mu = dot(rd, uSunDir);
    float y = rd.y;
    float airMass = 1.0 / (max(y, 0.0) + 0.11);
    vec3 betaR = vec3(0.42, 0.85, 1.75) * 0.42;
    vec3 trans = exp(-betaR * airMass * 0.65);
    vec3 rayleigh = vec3(0.13, 0.24, 0.48) * trans * 1.15 + vec3(0.06, 0.08, 0.12) * (1.0 - trans);
    float rPhase = 0.75 * (1.0 + mu * mu);
    float azWarm = spow(clamp(mu * 0.5 + 0.5, 0.0, 1.0), 6.0);
    vec3 horizon = mix(vec3(0.14, 0.17, 0.23), vec3(1.18, 0.52, 0.17), azWarm);
    float hz = exp(-max(y, 0.0) * 9.0);
    vec3 col = mix(rayleigh * (0.7 + 0.3 * rPhase), horizon, hz);

    float mie = hgPhase(mu, 0.76) * 0.20 + hgPhase(mu, 0.92) * 0.028;
    float sunAlt = sstep(-0.06, 0.12, uSunDir.y);
    vec3 mieCol = vec3(1.35, 0.62, 0.22) * mie * (0.9 + 1.3 * uShaft) * (1.0 - 0.72 * uSkyDark);
    col += mieCol * sunAlt;

    float cosR = cos(0.0115);
    float sunDisc = sstep(cosR - 0.00012, cosR + 0.00006, mu);
    float limb = sqrt(max(0.0, (mu - cosR) / (1.0 - cosR)));
    vec3 sunDiscCol = vec3(30.0, 17.5, 7.0) * (0.55 + 0.45 * limb) * (1.0 - 0.80 * uSkyDark);
    col += sunDiscCol * sunDisc * sunAlt;

    if (y < 0.0) {
        col = mix(col, vec3(0.11, 0.12, 0.14) * (1.0 - 0.5 * uSkyDark), sstep(0.0, -0.08, y));
    }
    col = mix(col, col * vec3(0.42, 0.47, 0.56), uSkyDark * 0.70);
    return max(col, vec3(0.0));
}
vec3 applyCloudsFast(vec3 col, vec3 rd) {
    if (rd.y < 0.012) return col;
    float t = (210.0 - uCamPos.y) / rd.y;
    vec2 uv = (uCamPos.xz + rd.xz * t) * 0.0024 + vec2(uTime * 0.0022, uTime * 0.0008);
    float c = fbm2(uv * 1.4 + 3.1);
    float cov = mix(0.45, 0.62, uSkyDark);
    float dens = sstep(1.0 - cov, 1.0 - cov + 0.30, c) * sstep(0.012, 0.14, rd.y);
    float mu = max(dot(rd, uSunDir), 0.0);
    float rim = spow(mu, 10.0) * (0.9 + 1.2 * uShaft) * (1.0 - 0.6 * uSkyDark);
    vec3 cloudCol = mix(vec3(0.11, 0.13, 0.17), vec3(0.06, 0.065, 0.085), uSkyDark) + vec3(1.1, 0.60, 0.24) * rim;
    float c2 = fbm2((uv + uSunDir.xz * 0.035) * 1.4 + 3.1);
    float thin = clamp((c - c2) * 4.0 + 0.35, 0.0, 1.0);
    cloudCol += vec3(0.9, 0.5, 0.22) * thin * spow(mu, 3.0) * (1.0 - uSkyDark * 0.6);
    return mix(col, cloudCol, dens * 0.88);
}
vec4 traceCloudsVolume(vec3 ro, vec3 rd) {
    if (rd.y < 0.006) return vec4(0.0, 0.0, 0.0, 1.0);
    float t0 = (135.0 - ro.y) / rd.y;
    float t1 = (365.0 - ro.y) / rd.y;
    if (t1 < 0.0 || t0 > 45000.0) return vec4(0.0, 0.0, 0.0, 1.0);
    t0 = max(t0, 0.0);
    t1 = min(t1, t0 + 16000.0);
    float dt = (t1 - t0) / float(uCloudSteps);
    float jitter = ign(gl_FragCoord.xy);
    float T = 1.0;
    vec3 accum = vec3(0.0);
    float mu = dot(rd, uSunDir);
    float silverPhase = spow(max(mu, 0.0), 7.0) * (1.1 + 1.4 * uShaft) * (1.0 - 0.65 * uSkyDark);
    for (int i = 0; i < uCloudSteps; i++) {
        float t = t0 + (float(i) + jitter) * dt;
        vec3 p = ro + rd * t;
        float d = cloudMap(p, true);
        if (d > 0.001) {
            float l1 = cloudMap(p + uSunDir * 32.0, false);
            float l2 = cloudMap(p + uSunDir * 85.0, false);
            float tauSun = (l1 * 32.0 + l2 * 45.0) * 2.6;
            float sunT = exp(-tauSun);
            float powder = 1.0 - exp(-d * 95.0);
            vec3 amb = mix(vec3(0.12, 0.15, 0.21), vec3(0.055, 0.065, 0.09), uSkyDark);
            vec3 sunC = vec3(2.6, 1.4, 0.55) * (1.0 - 0.45 * uSkyDark);
            vec3 cCol = amb * (0.65 + 0.35 * powder) + sunC * (sunT * 0.75 + powder * 0.18) + vec3(1.8, 1.0, 0.4) * silverPhase * sunT;
            float fog = 1.0 - exp(-t * 0.000045);
            vec3 fogC = skyBase(safeNorm(vec3(rd.x, max(rd.y, 0.03), rd.z)));
            cCol = mix(cCol, fogC, fog * 0.75);
            float sigma = d * 5.2;
            float stepT = exp(-sigma * dt);
            accum += T * (1.0 - stepT) * cCol;
            T *= stepT;
            if (T < 0.02) break;
        }
    }
    return vec4(accum, T);
}
vec3 skyRadiance(vec3 rd, bool volumeClouds) {
    vec3 col = skyBase(rd);
    if (volumeClouds) {
        vec4 cl = traceCloudsVolume(uCamPos, rd);
        return col * cl.w + cl.rgb;
    }
    return applyCloudsFast(col, rd);
}

// ---------------------------------------------------------------------------
// 玄武岩海蚀柱（返回 vec4(rgb, tHit)，未命中 tHit = -1）
// ---------------------------------------------------------------------------
vec4 stackParam(int i) {
    if (i == 0) return vec4(-118.0, 445.0, 62.0, 15.0);
    if (i == 1) return vec4(-62.0, 415.0, 46.0, 11.0);
    if (i == 2) return vec4(48.0, 470.0, 76.0, 17.0);
    if (i == 3) return vec4(92.0, 510.0, 52.0, 13.0);
    return vec4(138.0, 555.0, 38.0, 12.0);
}
float stackSDF(vec3 p, vec4 sp) {
    vec3 q = p - vec3(sp.x, SEA_Y, sp.y);
    float hFrac = clamp(q.y / sp.z, 0.0, 1.2);
    float ang = atan(q.z, q.x);
    // 柱状玄武岩六棱节理与不规则岸壁
    float angShape = 0.18 * cos(ang * 3.0 + sp.x) + 0.10 * sin(ang * 5.0 - sp.y * 0.1);
    float hexRidge = abs(sin(ang * 11.0)) * 0.11 + abs(sin(ang * 23.0 + q.y * 0.05)) * 0.04;
    float taper = 1.0 - 0.36 * hFrac + angShape;
    float rNow = sp.w * taper;
    float rHoriz = length(q.xz);
    float side = rHoriz - rNow + rNow * hexRidge - 0.45 * sp.w * (noise2(vec2(ang * 6.0, q.y * 0.12)) - 0.5);
    // 参差双尖顶与缺口（Reynisdrangar 式海蚀柱轮廓）
    float peakMod = 0.72 + 0.26 * noise2(q.xz * 0.085 + sp.x * 0.3) + 0.10 * sin(ang * 4.0 + sp.y);
    float topY = sp.z * peakMod;
    float cap = q.y - topY;
    // 底部礁石基座裙边
    float baseSkirt = length(q.xz) - sp.w * 1.45 + 0.6 * noise2(q.xz * 0.2) - max(0.0, 3.0 - q.y) * 2.2;
    float d = min(max(side, cap), max(baseSkirt, q.y - 4.5));
    return d * 0.62;
}
float mapStacks(vec3 p) {
    float d = 1e5;
    for (int i = 0; i < 5; i++) {
        vec4 sp = stackParam(i);
        if (abs(p.x - sp.x) < 40.0 && abs(p.z - sp.y) < 40.0) {
            d = min(d, stackSDF(p, sp));
        } else {
            float dx = max(abs(p.x - sp.x) - 22.0, 0.0);
            float dz = max(abs(p.z - sp.y) - 22.0, 0.0);
            d = min(d, sqrt(dx * dx + dz * dz) + 1.0);
        }
    }
    return d;
}
vec4 traceStacks(vec3 ro, vec3 rd, float tMax) {
    vec2 sb = rayBoxT(ro, rd, vec3(-145.0, SEA_Y - 1.0, 380.0), vec3(175.0, 96.0, 585.0));
    float t0 = max(sb.x, 0.0);
    float t1 = min(sb.y, tMax);
    if (sb.y < 0.0 || t0 >= t1) return vec4(0.0, 0.0, 0.0, -1.0);
    float t = t0;
    bool hit = false;
    for (int i = 0; i < uStackSteps; i++) {
        float d = mapStacks(ro + rd * t);
        if (d < max(0.06, t * 0.0006)) { hit = true; break; }
        t += d;
        if (t > t1) break;
    }
    if (!hit) return vec4(0.0, 0.0, 0.0, -1.0);
    vec3 p = ro + rd * t;
    float e = 0.08;
    vec3 n = safeNorm(vec3(
        mapStacks(p + vec3(e, 0, 0)) - mapStacks(p - vec3(e, 0, 0)),
        mapStacks(p + vec3(0, e, 0)) - mapStacks(p - vec3(0, e, 0)),
        mapStacks(p + vec3(0, 0, e)) - mapStacks(p - vec3(0, 0, e))));
    vec3 sunC = sunLightColor() * 0.22;
    float ndl = max(dot(n, uSunDir), 0.0);
    vec3 albedo = vec3(0.015, 0.017, 0.022) * (0.7 + 0.6 * noise3(p * 0.6));
    float rim = spow(1.0 - clamp(dot(n, -rd), 0.0, 1.0), 3.0);
    vec3 col = albedo * (vec3(0.30, 0.35, 0.42) + sunC * ndl * 0.8) + sunC * rim * 0.04;
    float surfBand = sstep(3.2, 0.4, p.y - SEA_Y);
    col = mix(col, vec3(0.48, 0.50, 0.51) * (0.7 + 0.5 * ndl), surfBand * 0.85);
    float fog = 1.0 - exp(-t * 0.00055);
    vec3 fogC = mix(skyBase(safeNorm(vec3(rd.x, 0.02, rd.z))), vec3(0.12, 0.16, 0.23), 0.52);
    return vec4(mix(col, fogC, fog * 0.78), t);
}

// ---------------------------------------------------------------------------
// Gerstner 海浪（返回 xyz 法线 + w 波峰系数）
// ---------------------------------------------------------------------------
vec4 gerstnerNormalCrest(vec2 xz, float t, float fw) {
    vec2 p = xz;
    vec2 grad = vec2(0.0);
    float crest = 0.0;
    float wSum = 0.0;
    for (int i = 0; i < uWaveSteps; i++) {
        float fi = float(i);
        float ang = -1.65 + fi * 0.21; // 主方向朝岸（-Z 偏转）
        vec2 d = vec2(cos(ang), sin(ang));
        float wl = 11.5 / spow(1.62, fi);
        float amp = 0.16 * spow(0.68, fi) * (1.0 + 0.45 * min(uGust, 2.0)) * bandAtten(wl, fw * 2.0);
        float k = 2.0 * PI / wl;
        float c = sqrt(9.8 / k);
        float ph = k * dot(d, p) - k * c * t * 0.85;
        grad += d * (k * amp * cos(ph));
        crest += amp * (sin(ph) * 0.5 + 0.5);
        wSum += amp;
    }
    float capAtt = bandAtten(0.09, fw * 2.5);
    vec2 cp = p * 9.0 + vec2(t * 1.3, -t * 2.1);
    grad += vec2(sin(cp.x + sin(cp.y * 0.7)), cos(cp.y + sin(cp.x * 0.8))) * 0.075 * capAtt;
    return vec4(-grad.x, 1.0, -grad.y, crest / max(wSum, 1e-4));
}

vec3 shadeOcean(vec3 ro, vec3 rd, float t, bool detail) {
    vec3 p = ro + rd * t;
    float fw = t * (2.0 * uTanHY / uRes.y) / max(uMagnify, 1.0) / max(abs(rd.y) * 6.0 + 0.08, 0.08);
    vec4 gn = gerstnerNormalCrest(p.xz, uTime, fw);
    vec3 n = safeNorm(gn.xyz);
    float crest = gn.w;
    vec3 v = -rd;
    float fres = 0.0204 + (1.0 - 0.0204) * spow(1.0 - clamp(dot(n, v), 0.0, 1.0), 5.0);
    vec3 r = safeNorm(reflect(rd, n) + vec3(0.0, 0.002, 0.0));
    vec3 refl = skyRadiance(r, false) * (r.y < 0.005 ? 0.35 : 0.85);
    vec3 sunC = sunLightColor();
    vec3 h = safeNorm(uSunDir + v);
    float ndh = max(dot(n, h), 0.0);
    float rough = mix(0.085, 0.20, clamp(fw * 3.0, 0.0, 1.0));
    float a2 = rough * rough * rough * rough;
    float denom = ndh * ndh * (a2 - 1.0) + 1.0;
    float dTerm = a2 / (PI * denom * denom + 1e-5);
    float spec = min(dTerm * fres * 0.35, 420.0);
    vec3 waterBody = vec3(0.006, 0.015, 0.022) * (1.0 - 0.4 * uSkyDark);
    float backLit = spow(max(dot(rd, uSunDir), 0.0), 3.0);
    vec3 sss = vec3(0.02, 0.11, 0.10) * clamp(crest * 1.6, 0.0, 1.0) * (0.4 + 1.8 * backLit) * (1.0 - uSkyDark * 0.6);
    vec3 col = mix(waterBody + sss, refl, fres) + sunC * spec;

    float foamNoise = fbm2_3oct(p.xz * 2.8 + vec2(uTime * 0.3, -uTime * 0.9));
    float crestFoam = sstep(0.48, 0.64, crest + foamNoise * 0.30) * sstep(0.25, 0.45, crest);
    float shore = sstep(33.0, 41.0, p.z) * sstep(52.0, 42.0, p.z);
    float shoreFoam = shore * sstep(0.40, 0.66, noise2(vec2(p.x * 0.7, p.z * 1.8 - uTime * 1.4)) + shore * 0.28);
    float foam = clamp(max(crestFoam, shoreFoam) * (detail ? 1.0 : 0.7), 0.0, 1.0);
    float ndl = max(dot(n, uSunDir), 0.0);
    vec3 foamCol = vec3(0.62, 0.63, 0.65) * (0.55 + 0.45 * ndl) * (1.0 - 0.35 * uSkyDark) + sunC * 0.04 * ndl;
    col = mix(col, foamCol, foam * 0.92);

    float fog = 1.0 - exp(-t * (0.0016 + 0.004 * uRain));
    vec3 fogC = skyBase(safeNorm(vec3(rd.x, 0.012, rd.z)));
    return mix(col, fogC, fog);
}

// ---------------------------------------------------------------------------
// 黄花近似着色（远景色带 LOD 与黄花朵共享色调基准）与湿沙
// ---------------------------------------------------------------------------
vec3 yellowFlowerColor(vec3 N, vec3 rd, float tDist) {
    vec3 V = -rd, L = uSunDir;
    if (dot(N, V) < 0.0) N = -N;
    vec3 sunC = sunLightColor() * (1.0 + 0.35 * uShaft * max(dot(L, V), 0.0));
    vec3 ambCol = mix(vec3(0.34, 0.32, 0.24), vec3(0.15, 0.15, 0.13), uSkyDark);
    vec3 albedo = vec3(0.98, 0.54, 0.016);
    float ndl = dot(N, L);
    float wrap = clamp((ndl + 0.62) / 1.62, 0.0, 1.0);
    float backLit = spow(clamp(dot(rd, L) * 0.5 + 0.5, 0.0, 1.0), 2.2);
    vec3 sss = vec3(1.0, 0.64, 0.03) * sunC * (clamp(0.42 - 0.65 * ndl, 0.0, 1.0) * 0.6 + backLit * 1.15) * 0.52;
    vec3 H = safeNorm(L + V);
    float gloss = spow(max(dot(N, H), 0.0), 36.0) * 0.07;
    vec3 col = albedo * (sunC * wrap * 0.42 + ambCol * 0.95) + sss + sunC * gloss;
    float fog = 1.0 - exp(-tDist * (0.0045 + 0.010 * uRain));
    return mix(col, skyBase(safeNorm(vec3(rd.x, 0.04, rd.z))), fog);
}

float traceSand(vec3 ro, vec3 rd, float tMax) {
    float rdy = abs(rd.y) < 1e-4 ? (rd.y >= 0.0 ? 1e-4 : -1e-4) : rd.y;
    float t0y = (0.55 - ro.y) / rdy;
    float t1y = (-2.3 - ro.y) / rdy;
    float t0 = max(min(t0y, t1y), 0.0);
    float t1 = min(max(t0y, t1y), min(tMax, 95.0));
    if (t0 >= t1) return -1.0;
    float dt = (t1 - t0) / float(uSandSteps);
    float prevT = t0;
    if ((ro + rd * t0).y - sandHeight((ro + rd * t0).xz, 0.002) <= 0.0) return t0;
    for (int i = 1; i < uSandSteps; i++) {
        float t = t0 + float(i) * dt;
        vec3 p = ro + rd * t;
        float d = p.y - sandHeight(p.xz, t * (2.0 * uTanHY / uRes.y) * 0.5);
        if (d < 0.0) {
            float a = prevT, b = t;
            for (int j = 0; j < 6; j++) {
                float m = 0.5 * (a + b);
                vec3 pm = ro + rd * m;
                if (pm.y - sandHeight(pm.xz, 0.001) < 0.0) b = m; else a = m;
            }
            return 0.5 * (a + b);
        }
        prevT = t;
    }
    return -1.0;
}

vec3 shadeWetSand(vec3 P, vec3 rd, float t) {
    float rayAng = (2.0 * uTanHY / uRes.y) / max(uMagnify, 1.0);
    float fw = t * rayAng / max(abs(rd.y) * 4.0 + 0.05, 0.05);
    float e = 0.004;
    float hC = sandHeight(P.xz, fw);
    float hX = sandHeight(P.xz + vec2(e, 0.0), fw);
    float hZ = sandHeight(P.xz + vec2(0.0, e), fw);
    vec3 n = safeNorm(vec3(-(hX - hC) / e, 1.0, -(hZ - hC) / e));

    float puddle = sstep(0.42, 0.62, noise2(P.xz * 0.85 + 7.1)) * sstep(0.03, -0.35, P.y);
    float yGroundPre = yellowPatch(P.x, P.z);
    float leafBump = noise2(P.xz * 26.0) - 0.5;
    n = safeNorm(mix(n, vec3(leafBump * 1.2, 1.0, -leafBump) , yGroundPre * 0.75));
    n = safeNorm(mix(n, vec3(0.0, 1.0, 0.0), puddle * 0.88 * (1.0 - yGroundPre)));
    vec3 V = -rd;
    float fres = 0.0204 + (1.0 - 0.0204) * spow(1.0 - clamp(dot(n, V), 0.0, 1.0), 5.0);
    vec3 r = reflect(rd, n);
    r.y = max(r.y, 0.002);
    r = safeNorm(r);
    vec3 refl = skyRadiance(r, false);
    float yPatch = yellowPatch(P.x + r.x * 1.2, P.z + r.z * 1.2);
    refl = mix(refl, vec3(0.42, 0.26, 0.04) * (1.0 - 0.4 * uSkyDark), yPatch * sstep(0.28, 0.02, r.y) * 0.55);

    vec3 H = safeNorm(uSunDir + V);
    float ndh = max(dot(n, H), 0.0);
    float rough = mix(0.17, 0.06, puddle);
    float a2 = rough * rough * rough * rough;
    float dd = ndh * ndh * (a2 - 1.0) + 1.0;
    float spec = min((a2 / (PI * dd * dd + 1e-5)) * fres * 0.25, 200.0);

    vec3 sandAlbedo = vec3(0.011, 0.012, 0.014) * (0.75 + 0.5 * noise2(P.xz * 55.0) * bandAtten(0.018, fw));
    float yGround = yellowPatch(P.x, P.z);
    
    float ndl = max(dot(n, uSunDir), 0.0);
    float fresFol = fres * (1.0 - 0.85 * yGroundPre);
    vec3 folAlbedo = mix(sandAlbedo, vec3(0.028, 0.042, 0.014) * (0.7 + 0.6 * noise2(P.xz * 18.0)), yGroundPre);
    vec3 col = folAlbedo * (sunLightColor() * ndl * 0.20 + vec3(0.16, 0.19, 0.24)) + refl * fresFol * (0.75 + 0.25 * puddle) + sunLightColor() * spec * (1.0 - 0.8 * yGroundPre);
    float glint = spow(noise2(P.xz * 420.0), 18.0) * bandAtten(0.003, fw);
    col += sunLightColor() * glint * fres * 0.35;

    float farBlend = sstep(5.0, 11.0, t) * yGround;
    if (farBlend > 0.001) {
        vec2 cellUv = P.xz / 0.09;
        vec2 cid = floor(cellUv);
        vec2 hsh = hash22(cid);
        float dCell = length(fract(cellUv) - (0.2 + 0.6 * hsh));
        float dots = sstep(0.52, 0.20, dCell);
        vec3 farBloom = yellowFlowerColor(safeNorm(vec3(0.0, 1.0, -0.2)), rd, t);
        col = mix(col, farBloom * (0.7 + 0.3 * dots), farBlend * (0.45 + 0.55 * dots));
    }

    float surfEdge = sstep(33.0, 39.0, P.z) * sstep(44.0, 40.0, P.z);
    float bubble = sstep(0.62, 0.8, noise2(P.xz * 5.0 + vec2(0.0, uTime * 0.6)));
    col = mix(col, vec3(0.40, 0.41, 0.42), surfEdge * bubble * 0.5);

    float fog = 1.0 - exp(-t * (0.0045 + 0.011 * uRain));
    return mix(col, skyBase(safeNorm(vec3(rd.x, 0.035, rd.z))), fog);
}
