#version 430 core
in vec2 v_uv;
out vec4 outCol;

uniform sampler2D uSrc;
uniform vec2 uTexel;
uniform float uThreshold;

vec3 cleanCol(vec3 c) {
    if (any(isnan(c)) || any(isinf(c))) return vec3(0.0);
    return clamp(c, vec3(0.0), vec3(60000.0));
}

vec3 prefilter(vec3 c) {
    c = cleanCol(c);
    if (uThreshold < 0.0) return c;
    float br = max(c.r, max(c.g, c.b));
    float knee = uThreshold * 0.65;
    float soft = clamp(br - uThreshold + knee, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee + 1e-4);
    float contrib = max(soft, br - uThreshold) / max(br, 1e-4);
    return c * max(contrib, 0.0);
}

void main() {
    vec2 t = uTexel;
    vec3 c0 = cleanCol(texture(uSrc, v_uv).rgb);
    vec3 c1 = cleanCol(texture(uSrc, v_uv + vec2(-t.x, -t.y)).rgb);
    vec3 c2 = cleanCol(texture(uSrc, v_uv + vec2( t.x, -t.y)).rgb);
    vec3 c3 = cleanCol(texture(uSrc, v_uv + vec2(-t.x,  t.y)).rgb);
    vec3 c4 = cleanCol(texture(uSrc, v_uv + vec2( t.x,  t.y)).rgb);
    vec3 c5 = cleanCol(texture(uSrc, v_uv + vec2(-2.0 * t.x, 0.0)).rgb);
    vec3 c6 = cleanCol(texture(uSrc, v_uv + vec2( 2.0 * t.x, 0.0)).rgb);
    vec3 c7 = cleanCol(texture(uSrc, v_uv + vec2(0.0, -2.0 * t.y)).rgb);
    vec3 c8 = cleanCol(texture(uSrc, v_uv + vec2(0.0,  2.0 * t.y)).rgb);
    vec3 sum = c0 * 0.25 + (c1 + c2 + c3 + c4) * 0.125 + (c5 + c6 + c7 + c8) * 0.0625;
    outCol = vec4(prefilter(sum), 1.0);
}
