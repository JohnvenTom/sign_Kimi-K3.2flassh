#version 430 core
in vec2 v_uv;
out vec4 outCol;

uniform sampler2D uDof;
uniform sampler2D uMeta;
uniform sampler2D uOsd;
uniform sampler2D uBloom0;
uniform sampler2D uBloom1;
uniform sampler2D uBloom2;
uniform sampler2D uBloom3;
uniform sampler2D uBloom4;

uniform vec2 uOutRes;     // 1920x1080
uniform vec2 uSceneRes;   // 场景纹理尺寸
uniform vec4 uPicRect;    // px0, py0, pw, ph（左上角像素坐标）
uniform float uEV;
uniform float uBaseExposure;
uniform float uBloomStrength;
uniform float uPeaking;
uniform float uIris;
uniform float uTime;
uniform float uFocusDist;
uniform float uFNumber;
uniform float uMagnify;
const float PI = 3.14159265359;

vec3 sampleBloom(sampler2D tex, vec2 uv, vec2 res) {
    vec2 o = 0.5 / res;
    return (texture(tex, uv + vec2(-o.x, -o.y)).rgb +
            texture(tex, uv + vec2( o.x, -o.y)).rgb +
            texture(tex, uv + vec2(-o.x,  o.y)).rgb +
            texture(tex, uv + vec2( o.x,  o.y)).rgb) * 0.25;
}

// ACES 拟合（电影级高光滚降，保留亮部层次）
vec3 acesFilm(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 linearToSrgb(vec3 c) {
    c = max(c, vec3(0.0));
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}

float sdRoundBox(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + r;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}

void main() {
    // pTop 为左上角原点像素坐标，与 Pillow OSD 完全一致
    vec2 pTop = vec2(v_uv.x * uOutRes.x, (1.0 - v_uv.y) * uOutRes.y);
    // 玻璃圆角矩形中心精确值（与 config / ui_link 保持一致，通过宏外参数传入更稳，这里用固定布局）
    vec3 col = vec3(0.004, 0.004, 0.005);

    // 判断是否在玻璃内部（玻璃外圈由 phone pass 的橡胶框进一步覆盖，这里先给出玻璃底色）
    // 玻璃外框常量: x0=248, y0=34, w=1424, h=1012
    vec2 gCenter = vec2(960.0, 540.0);
    float dGlass = sdRoundBox(pTop - gCenter, vec2(712.0, 506.0), 22.0);
    if (dGlass < 0.0) {
        col = vec3(0.006, 0.006, 0.007); // OLED 黑位
        vec2 prMin = uPicRect.xy;
        vec2 prMax = uPicRect.xy + uPicRect.zw;
        if (pTop.x >= prMin.x && pTop.x <= prMax.x && pTop.y >= prMin.y && pTop.y <= prMax.y) {
            vec2 suv = vec2((pTop.x - uPicRect.x) / uPicRect.z, 1.0 - (pTop.y - uPicRect.y) / uPicRect.w);
            vec3 hdr = texture(uDof, suv).rgb;
            vec2 bres0 = vec2(textureSize(uBloom0, 0));
            vec2 bres1 = vec2(textureSize(uBloom1, 0));
            vec2 bres2 = vec2(textureSize(uBloom2, 0));
            vec2 bres3 = vec2(textureSize(uBloom3, 0));
            vec2 bres4 = vec2(textureSize(uBloom4, 0));
            vec3 bloom = sampleBloom(uBloom0, suv, bres0) * 0.30 +
                         sampleBloom(uBloom1, suv, bres1) * 0.26 +
                         sampleBloom(uBloom2, suv, bres2) * 0.22 +
                         sampleBloom(uBloom3, suv, bres3) * 0.14 +
                         sampleBloom(uBloom4, suv, bres4) * 0.08;
            hdr += bloom * uBloomStrength;

            // 曝光与影调
            vec3 c = hdr * uBaseExposure * exp2(uEV);
            c = acesFilm(c * 0.88);
            // 低饱和、高动态、暗部保留细节的电影色调
            float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
            c = mix(vec3(luma), c, 0.86);
            c = mix(c, c * vec3(1.05, 1.0, 0.94), smoothstep(0.30, 1.2, luma));
            c = mix(c, c * vec3(0.90, 0.98, 1.10), (1.0 - smoothstep(0.0, 0.22, luma)) * 0.40);
            c = pow(max(c, vec3(0.0)), vec3(1.06)) * 1.03;
            c += vec3(0.004, 0.0045, 0.006) * (1.0 - luma); // 柔和黑位托底（暗部细节）
            vec3 disp = linearToSrgb(c);

            // MF 峰值对焦（红峰线，严格落在 CoC≈0 的高对比边缘）
            if (uPeaking > 0.001) {
                vec2 px = 1.0 / uSceneRes;
                float l0 = dot(texture(uDof, suv).rgb, vec3(0.333));
                float lL = dot(texture(uDof, suv - vec2(px.x * 1.5, 0.0)).rgb, vec3(0.333));
                float lR = dot(texture(uDof, suv + vec2(px.x * 1.5, 0.0)).rgb, vec3(0.333));
                float lD = dot(texture(uDof, suv - vec2(0.0, px.y * 1.5)).rgb, vec3(0.333));
                float lU = dot(texture(uDof, suv + vec2(0.0, px.y * 1.5)).rgb, vec3(0.333));
                float edge = abs(l0 * 2.0 - lL - lR) + abs(l0 * 2.0 - lD - lU);
                float zS = max(texture(uMeta, suv).a, 0.11);
                float fM = 0.055;
                float coc = min((fM*fM*abs(zS - uFocusDist))/(uFNumber*max(uFocusDist - fM, 0.06)*zS) * (uSceneRes.x / 0.036) * uMagnify, 64.0);
                float focusMask = exp(-coc * 1.2);
                float pk = clamp(edge * 4.2, 0.0, 1.0) * focusMask * uPeaking;
                disp = mix(disp, vec3(1.0, 0.09, 0.03), clamp(pk * 1.8, 0.0, 0.95));
            }

            // 机械光圈叶片虹膜（片头开镜 / 片尾收光）
            if (uIris < 0.999) {
                vec2 ip = pTop - gCenter;
                float r = length(ip);
                float ang = atan(ip.y, ip.x);
                float bladePeriod = 2.0 * PI / 9.0;
                float localA = mod(ang + 0.35, bladePeriod) - 0.5 * bladePeriod;
                float polyR = cos(0.5 * bladePeriod) / cos(localA);
                float openR = uIris * uIris * 980.0;
                float mask = smoothstep(openR * polyR + 2.0, openR * polyR - 2.0, r);
                disp *= mask;
            }
            col = disp;
        }

        // OLED 面板内玻璃边缘暗角
        float corner = clamp(-dGlass / 120.0, 0.0, 1.0);
        col *= mix(0.45, 1.0, corner);
    }

    // 叠加 EVF OSD（Pillow 顶左原点 -> 翻转 V 采样）
    vec4 osd = texture(uOsd, vec2(v_uv.x, 1.0 - v_uv.y));
    col = mix(col, osd.rgb, osd.a);

    outCol = vec4(col, 1.0);
}
