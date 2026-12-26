#version 430 core
in vec2 v_uv;
out vec4 outCol;

uniform sampler2D uImg;      // Blender 16-bit PNG 载入后的线性光纹理（0..1+）
uniform sampler2D uOsd;
uniform sampler2D uBloom0;
uniform sampler2D uBloom1;
uniform sampler2D uBloom2;
uniform sampler2D uBloom3;
uniform sampler2D uBloom4;
uniform vec2 uOutRes;
uniform vec4 uPicRect;       // 活动 16:9 画面区（左上角像素坐标 x, y, w, h）
uniform vec2 uGlassCenter;
uniform vec2 uGlassHalf;
uniform float uBloomStrength;
uniform float uIris;
uniform float uPeaking;
uniform float uContrast;

const float PI = 3.14159265359;

vec3 linearToSrgb(vec3 c) {
    c = max(c, vec3(0.0));
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}

float sdRoundBox(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + r;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}

void main() {
    vec2 pTop = vec2(v_uv.x * uOutRes.x, (1.0 - v_uv.y) * uOutRes.y);
    float dGlass = sdRoundBox(pTop - uGlassCenter, uGlassHalf, 16.0);
    vec3 col = vec3(0.004, 0.004, 0.005);

    if (dGlass < 0.0) {
        vec2 prMin = uPicRect.xy;
        vec2 prMax = uPicRect.xy + uPicRect.zw;
        if (pTop.x >= prMin.x && pTop.x <= prMax.x && pTop.y >= prMin.y && pTop.y <= prMax.y) {
            vec2 suv = vec2((pTop.x - uPicRect.x) / uPicRect.z, 1.0 - (pTop.y - uPicRect.y) / uPicRect.w);
            vec3 lin = texture(uImg, suv).rgb;

            vec2 b0 = vec2(textureSize(uBloom0, 0));
            vec2 b1 = vec2(textureSize(uBloom1, 0));
            vec2 b2 = vec2(textureSize(uBloom2, 0));
            vec2 b3 = vec2(textureSize(uBloom3, 0));
            vec2 b4 = vec2(textureSize(uBloom4, 0));
            vec3 bloom = texture(uBloom0, suv).rgb * 0.32 +
                         texture(uBloom1, suv).rgb * 0.26 +
                         texture(uBloom2, suv).rgb * 0.20 +
                         texture(uBloom3, suv).rgb * 0.14 +
                         texture(uBloom4, suv).rgb * 0.08;
            // 光晕在显示亮度上加成（柔和 halation）
            float lum = dot(lin, vec3(0.2126, 0.7152, 0.0722));
            col = lin + bloom * uBloomStrength;

            // 低饱和电影色调微调
            float l2 = dot(col, vec3(0.2126, 0.7152, 0.0722));
            col = mix(vec3(l2), col, 0.90);
            // 柔和 S 对比
            col = mix(col, smoothstep(0.0, 1.0, col), 0.32 * uContrast);
            col *= vec3(0.88, 0.91, 0.98);
            col = clamp(col, 0.0, 1.0);

            // MF 峰值红边（高对比细节处叠红）
            if (uPeaking > 0.001) {
                vec2 px = 1.0 / vec2(textureSize(uImg, 0));
                vec3 n1 = texture(uImg, suv + vec2(px.x * 1.5, 0.0)).rgb;
                vec3 n2 = texture(uImg, suv - vec2(px.x * 1.5, 0.0)).rgb;
                vec3 n3 = texture(uImg, suv + vec2(0.0, px.y * 1.5)).rgb;
                vec3 n4 = texture(uImg, suv - vec2(0.0, px.y * 1.5)).rgb;
                float edge = length(n1 - n2) + length(n3 - n4);
                float pk = clamp(edge * 2.5, 0.0, 1.0) * uPeaking;
                col = mix(col, vec3(1.0, 0.1, 0.03), pk * 0.75);
            }

            if (uIris < 0.999) {
                vec2 ip = pTop - uGlassCenter;
                float r = length(ip);
                float ang = atan(ip.y, ip.x);
                float bp = 2.0 * PI / 9.0;
                float la = mod(ang + 0.35, bp) - 0.5 * bp;
                float polyR = cos(0.5 * bp) / cos(la);
                float openR = uIris * uIris * (uGlassHalf.x * 1.38);
                float mask = smoothstep(openR * polyR + 2.0, openR * polyR - 2.0, r);
                col *= mask;
            }
            col = linearToSrgb(col);
        }
    }

    vec4 osd = texture(uOsd, vec2(v_uv.x, 1.0 - v_uv.y));
    col = mix(col, osd.rgb, osd.a);
    outCol = vec4(col, 1.0);
}
