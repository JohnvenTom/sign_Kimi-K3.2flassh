#version 430 core
in vec2 v_uv;
out vec4 outCol;

uniform sampler2D uScreen;
uniform vec2 uOutRes;
uniform float uTime;
uniform int uFrame;
uniform float uTremor;
uniform float uGrain;
uniform float uMoire;
uniform float uEyepiece;
uniform float uCA;
uniform float uFadeOsdBlack;
uniform vec2 uGlassCenter;
uniform vec2 uGlassHalf;
uniform vec2 uRubberHalf;

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
float noise2(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash12(i), hash12(i + vec2(1, 0)), u.x),
               mix(hash12(i + vec2(0, 1)), hash12(i + vec2(1, 1)), u.x), u.y);
}
float sdRoundBox(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + r;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}

void main() {
    vec2 px = v_uv * uOutRes; // GL 坐标（左下原点）
    vec2 pTop = vec2(px.x, uOutRes.y - px.y); // 顶左原点像素坐标

    // 1. tremor：手持手机低频呼吸晃动 + 中频手抖 + 微小旋转（作用于整个目镜总成）
    float t = uTime;
    float tx = uTremor * (0.0030 * sin(t * 1.63) + 0.0016 * sin(t * 3.91 + 1.3) + 0.0007 * sin(t * 11.7 + 2.1) + 0.00035 * sin(t * 23.3));
    float ty = uTremor * (0.0026 * cos(t * 1.27 + 0.4) + 0.0015 * sin(t * 4.53 + 2.2) + 0.0006 * cos(t * 13.1));
    float ang = uTremor * 0.0022 * (sin(t * 0.97) + 0.45 * sin(t * 2.83 + 1.0));
    vec2 cUV = vec2(0.5);
    vec2 dUV = v_uv - cUV;
    float ca = cos(ang), sa = sin(ang);
    dUV = mat2(ca, -sa, sa, ca) * dUV;
    // 目镜框整体在画面中轻微偏心漂移
    vec2 evUV = cUV + dUV + vec2(tx, ty);

    vec2 pEvTop = vec2(evUV.x * uOutRes.x, (1.0 - evUV.y) * uOutRes.y);
    vec2 gCenter = uGlassCenter;
    vec2 relG = pEvTop - gCenter;

    // 橡胶目镜外轮廓（包在玻璃外侧的一圈柔软胶圈）
    float dOuterRubber = sdRoundBox(relG, uRubberHalf, 52.0 * (uGlassHalf.y / 506.0));
    float dGlass = sdRoundBox(relG, uGlassHalf, 22.0 * (uGlassHalf.y / 506.0));

    vec3 col = vec3(0.002, 0.002, 0.0025);

    if (dOuterRubber < 0.0) {
        if (dGlass < 0.0) {
            // ---- 目镜玻璃内画面 ----
            vec2 dirN = relG / uGlassHalf;
            float r2 = dot(dirN, dirN);
            // 边缘色散（eyepiece 色散随半径平方增大）
            float caScale = uCA * uEyepiece * (0.18 + 0.82 * clamp(r2 * 0.7, 0.0, 1.4));
            vec2 caUV = normalize(relG + vec2(1e-4)) * caScale * 0.25;
            vec3 sR = texture(uScreen, evUV + caUV).rgb;
            vec3 sG = texture(uScreen, evUV).rgb;
            vec3 sB = texture(uScreen, evUV - caUV).rgb;
            vec3 scr = vec3(sR.r, sG.g, sB.b);

            // 目镜光学暗角与橡胶内圈遮光阴影
            float vig = 1.0 - uEyepiece * 0.34 * pow(clamp(r2 * 0.62, 0.0, 1.6), 1.5);
            float rimShadow = mix(0.52, 1.0, smoothstep(0.0, -26.0, dGlass));
            scr *= vig * rimShadow;

            // 玻璃微弱反光（手机拍摄镜头/目镜玻璃的淡淡镀膜反光）
            float sheen = smoothstep(0.35, 0.95, 1.0 - abs(dirN.x * 0.6 + dirN.y * 0.8 - 0.25));
            scr += vec3(0.010, 0.012, 0.014) * sheen * uEyepiece;

            // ---- moire：手机传感器采样与 OLED 栅格失配产生的低频虹彩干涉带 ----
            float lum = dot(scr, vec3(0.299, 0.587, 0.114));
            float moireVis = smoothstep(0.04, 0.35, lum) * (1.0 - 0.40 * smoothstep(0.85, 1.0, lum));
            float phA = dot(pEvTop, vec2(0.058, 0.021)) + uTime * 0.35;
            float phB = dot(pEvTop, vec2(-0.031, 0.049)) - uTime * 0.22;
            float env = 0.5 + 0.5 * sin(phA * 0.35 + phB * 0.22);
            vec3 irid = vec3(sin(phA), sin(phA + 1.05), sin(phA + 2.1)) * 0.5
                      + vec3(sin(phB + 2.0), sin(phB), sin(phB + 1.1)) * 0.35;
            scr += irid * (uMoire * 0.032 * moireVis * env);
            scr *= 1.0 + (sin(phA * 1.7 + phB) * uMoire * 0.016) * moireVis;

            // OLED RGB 子像素竖条微结构（导数抗锯齿防止硬混叠）
            float stripeFreq = 2.094;
            float fw = fwidth(pEvTop.x * stripeFreq);
            float aa = 1.0 - smoothstep(0.8, 2.2, fw);
            float subPhase = pEvTop.x * stripeFreq;
            vec3 subpix = vec3(sin(subPhase), sin(subPhase - 2.094), sin(subPhase + 2.094));
            scr *= 1.0 + subpix * (uMoire * 0.014 * aa) * moireVis;

            // 极细微 OLED 刷新滚降带
            float rollBand = sin(pEvTop.y * 0.011 - uTime * 42.0);
            scr *= 1.0 - 0.004 * rollBand;

            col = scr;
        } else {
            // ---- 橡胶目镜框材质：细腻橡胶颗粒 + 内缘切面高光 ----
            float rubberTex = noise2(pEvTop * 0.85) * 0.5 + noise2(pEvTop * 3.1) * 0.35 + hash12(floor(pEvTop)) * 0.15;
            // 外斜面朝向画面外，内侧唇边朝向玻璃
            float lipHighlight = exp(-pow((dGlass + 14.0) / 7.5, 2.0));
            float outerBevel = smoothstep(-38.0, 0.0, dOuterRubber) * smoothstep(6.0, -8.0, dGlass);
            vec3 rubberBase = vec3(0.012, 0.0125, 0.014) * (0.75 + 0.55 * rubberTex);
            // 屏幕余光映在胶圈内侧的微弱暖光
            float glowSpill = exp(-max(dGlass, 0.0) / 38.0);
            vec3 spill = vec3(0.028, 0.022, 0.016) * glowSpill;
            vec3 lipLight = vec3(0.016, 0.016, 0.017) * lipHighlight * (0.7 + 0.3 * sin(atan(relG.y, relG.x) * 2.0 + 1.2));
            col = rubberBase + spill + lipLight + vec3(0.010) * outerBevel;
        }
    }

    // ---- grain：随 ISO 变化的 CMOS 动态噪点（三角分布近似高斯 + 亮度响应曲线） ----
    vec2 seedP = floor(px) + vec2(float(uFrame) * 17.13, float(uFrame) * 91.71);
    float n1 = hash12(seedP);
    float n2 = hash12(seedP + vec2(131.7, 57.3));
    float n3 = hash12(seedP + vec2(311.9, 19.1));
    float n4 = hash12(seedP + vec2(73.1, 211.7));
    float lumaN = (n1 + n2 - 1.0);
    float cNoiseR = (n2 + n3 - 1.0);
    float cNoiseB = (n1 + n4 - 1.0);
    float lum = dot(max(col, vec3(0.0)), vec3(0.299, 0.587, 0.114));
    // 暗部读出噪声与中间调明显、亮部较干净；纯黑外框仍保留手机传感器黑场噪声
    float resp = mix(1.25, 0.38, smoothstep(0.08, 0.85, lum)) * (0.55 + 0.45 * smoothstep(0.0, 0.05, lum));
    vec3 grainVec = vec3(lumaN) * 0.82 + vec3(cNoiseR - lumaN * 0.5, lumaN * 0.4 - 0.5 * (n3 - 0.5), cNoiseB - lumaN * 0.5) * 0.36;
    col += grainVec * uGrain * resp;

    col = clamp(col, 0.0, 1.0);
    outCol = vec4(col, 1.0);
}
