// 环境层渲染器：输出 vec4(HDR 颜色, 视线方向线性深度 z)
void main() {
    vec2 ndcScreen = v_uv * 2.0 - 1.0;
    vec2 ndc = uMagCenter + ndcScreen / uMagnify;
    vec3 rd = safeNorm(uCamFwd + ndc.x * uTanHX * uCamRight + ndc.y * uTanHY * uCamUp);
    vec3 ro = uCamPos;

    float tSea = rd.y < -1e-5 ? (SEA_Y - ro.y) / rd.y : 1e6;
    float tSand = traceSand(ro, rd, min(tSea, 95.0));
    if (tSand < 0.0) tSand = 1e6;

    vec4 st = traceStacks(ro, rd, min(tSand, tSea));
    float tRock = st.w > 0.0 ? st.w : 1e6;

    vec3 col;
    float tHit;
    if (tRock < min(tSand, tSea)) {
        tHit = tRock;
        col = st.rgb;
    } else if (tSand < tSea) {
        tHit = tSand;
        col = shadeWetSand(ro + rd * tSand, rd, tSand);
    } else if (tSea < 1e5) {
        tHit = tSea;
        col = shadeOcean(ro, rd, tSea, true);
    } else {
        tHit = 1e6;
        col = skyRadiance(rd, true);
    }

    float zView = tHit < 1e5 ? dot(rd * tHit, uCamFwd) : 8000.0;
    zView = clamp(zView, 0.1, 8000.0);
    if (any(isnan(col)) || any(isinf(col))) col = vec3(0.0);
    outColor = vec4(clamp(col, vec3(0.0), vec3(60000.0)), zView);
}
