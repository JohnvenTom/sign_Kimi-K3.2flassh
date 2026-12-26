// 植被与水滴层渲染器：在 env 层之上做真实三维光线步进、遮挡合成与水滴折射
uniform sampler2D uEnvTex;

uniform vec4 uPopCenter[9];
uniform vec4 uPopBX[9];
uniform vec4 uPopBY[9];
uniform vec4 uPopBZ[9];
uniform vec4 uPopBase[9];
uniform vec4 uPopParam[9];

uniform vec4 uDrop0Pos;
uniform vec4 uDrop1Pos;
uniform vec3 uDrop0Scale;
uniform vec3 uDrop1Scale;
uniform float uDrop0Zc;
uniform float uDrop1Zc;
uniform float uDrop0BFD;
uniform float uDrop1BFD;
uniform int uNumPops;
uniform int uStemSegs;
uniform int uStemSteps;

const float PETAL_PHI0 = -0.62;
const float PETAL_STEP = 1.2566370614;
const float PETAL_HALF_ANGLE = 0.96;
const float R_PETAL = 0.0285;

vec3 toLocalDir(vec3 v, vec3 bx, vec3 by, vec3 bz) {
    return vec3(dot(v, bx), dot(v, by), dot(v, bz));
}
vec3 toWorldDir(vec3 v, vec3 bx, vec3 by, vec3 bz) {
    return bx * v.x + by * v.y + bz * v.z;
}

// ---------------------------------------------------------------------------
// 虞美人花瓣与花心
// ---------------------------------------------------------------------------
float petalSheetY(float r, float aRel, float seed) {
    float u = r / R_PETAL;
    float cup = 0.0102 * u * u + 0.0030 * (u * u * u * u);
    float crinkle = 0.00120 * spow(max(u, 0.0), 1.2) * sin(23.0 * aRel + seed)
                  + 0.00058 * u * sin(41.0 * aRel - 1.7 * seed)
                  + 0.00030 * u * sin(9.0 * aRel + 2.0 * seed);
    return cup + crinkle;
}
float petalRimR(float aRel, float seed) {
    float ar = aRel / PETAL_HALF_ANGLE;
    float edge = max(0.0, 1.0 - ar * ar);
    float rScale = 0.94 + 0.10 * sin(seed * 7.13);
    float base = R_PETAL * rScale * (0.62 + 0.38 * spow(edge, 0.30));
    float lobes = 0.00065 * sin(aRel * 13.0 + seed) + 0.00035 * sin(aRel * 29.0 - seed);
    float serr = 0.00030 * (0.5 + 0.5 * sin(aRel * 97.0 + seed * 3.1));
    return base + lobes * edge - serr * (0.4 + 0.6 * edge);
}
float petalLocalSDF(vec3 p, float aRel, float seed) {
    float r = max(length(p.xz), 0.001);
    float rr = petalRimR(aRel, seed);
    float ys = petalSheetY(r, aRel, seed);
    float dv = abs(p.y - ys) - 0.00022;
    float dr = r - rr;
    float da = (abs(aRel) - PETAL_HALF_ANGLE) * r;
    float db = 0.0030 - r;
    float dFoot = max(max(dr, da), db);
    vec2 w = vec2(dv, dFoot);
    float d = min(max(dv, dFoot), 0.0) + length(max(w, 0.0)) - 0.00015;
    return d * 0.46;
}
vec2 flowerCenterSDF(vec3 p) {
    float podR = 0.0035, podH = 0.0027;
    vec3 q = p - vec3(0.0, podH * 0.6, 0.0);
    vec2 d2 = abs(vec2(length(q.xz) - podR + 0.0006, q.y)) - vec2(podR * 0.82, podH * 0.55);
    float pod = (min(max(d2.x, d2.y), 0.0) + length(max(d2, 0.0)) - 0.00045);
    float rXZ = length(p.xz);
    float ang = atan(p.z, p.x);
    float stamenBump = 0.00045 * sin(ang * 88.0) * cos((p.y - 0.003) * 900.0);
    float stamen = length(vec2(rXZ - 0.0056, p.y - 0.0032)) - 0.0016 + stamenBump * 0.5;
    stamen = max(stamen, p.y - 0.0060);
    stamen = max(stamen, 0.0012 - rXZ);
    return pod < stamen ? vec2(pod, 2.0) : vec2(stamen, 3.0);
}
vec2 mapPoppyLocal(vec3 p, float seed) {
    float ang = atan(p.z, p.x);
    float bestD = 1.0;
    float bestMat = 0.0;
    for (int k = 0; k < 5; k++) {
        float phi = PETAL_PHI0 + float(k) * PETAL_STEP;
        float aRel = wrapPi(ang - phi);
        float seedK = seed + float(k) * 1.71;
        float d = petalLocalSDF(p, aRel, seedK);
        if (d < bestD) {
            bestD = d;
            bestMat = 1.0 + float(k) * 0.01;
        }
    }
    vec2 c = flowerCenterSDF(p);
    if (c.x < bestD) {
        bestD = c.x;
        bestMat = c.y;
    }
    return vec2(bestD, bestMat);
}
vec3 poppyLocalNormal(vec3 p, float seed, float eps) {
    vec3 e1 = vec3(eps, -eps, -eps);
    vec3 e2 = vec3(-eps, -eps, eps);
    vec3 e3 = vec3(-eps, eps, -eps);
    vec3 e4 = vec3(eps, eps, eps);
    return safeNorm(e1 * mapPoppyLocal(p + e1, seed).x +
                    e2 * mapPoppyLocal(p + e2, seed).x +
                    e3 * mapPoppyLocal(p + e3, seed).x +
                    e4 * mapPoppyLocal(p + e4, seed).x);
}
vec4 dominantPetal(vec3 p, float seed) {
    float ang = atan(p.z, p.x);
    float best = 1e5;
    float r = length(p.xz);
    float bA = 0.0, bRim = R_PETAL, bK = 0.0;
    for (int k = 0; k < 5; k++) {
        float phi = PETAL_PHI0 + float(k) * PETAL_STEP;
        float aRel = wrapPi(ang - phi);
        if (abs(aRel) > PETAL_HALF_ANGLE) continue;
        float seedK = seed + float(k) * 1.71;
        float ys = petalSheetY(r, aRel, seedK);
        float score = abs(p.y - ys) - 0.0002 * (1.0 - abs(aRel) / PETAL_HALF_ANGLE);
        if (score < best) {
            best = score;
            bK = float(k);
            bA = aRel;
            bRim = petalRimR(aRel, seedK);
        }
    }
    return vec4(r, bA, bRim, bK);
}

vec3 shadePetalSurface(vec3 Nw, vec3 rd, int k, float r, float aRel, float rimR, float seed,
                       float fw, float tDist, vec3 bx, vec3 by, vec3 bz) {
    vec3 V = -rd;
    vec3 L = uSunDir;
    float uR = clamp(r / max(rimR, 1e-4), 0.0, 1.0);
    vec3 N = dot(Nw, V) >= 0.0 ? Nw : -Nw;

    float attC = bandAtten(0.0045, fw);
    float attV = bandAtten(0.00085, fw);
    float eps = 0.00018;
    vec2 q = vec2(r * 210.0, aRel * 34.0) + float(k) * 7.3;
    float h0 = fbm2_3oct(q);
    float hx = fbm2_3oct(q + vec2(eps * 210.0, 0.0));
    float hy = fbm2_3oct(q + vec2(0.0, eps * 34.0));
    float phiK = PETAL_PHI0 + float(k) * PETAL_STEP;
    vec3 T1 = safeNorm(toWorldDir(vec3(-sin(phiK), 0.0, cos(phiK)), bx, by, bz));
    vec3 T2 = safeNorm(cross(N, T1));
    float veinSlope = cos(aRel * 148.0 + 1.2 * sin(r * 190.0)) * attV * 0.20;
    vec3 Nb = safeNorm(N + T1 * ((hx - h0) * 10.0 * attC) + T2 * ((hy - h0) * 10.0 * attC + veinSlope));

    vec3 sunC = sunLightColor() * (1.0 + 0.35 * uShaft * max(dot(L, -V), 0.0));
    float skyVis = 0.65 + 0.35 * uR;
    vec3 skyAmb = mix(vec3(0.30, 0.35, 0.43), vec3(0.13, 0.14, 0.17), uSkyDark) * skyVis;
    float ndl = dot(N, L);
    float wrap = clamp((ndl + 0.38) / 1.38, 0.0, 1.0);
    float backLit = spow(clamp(dot(rd, L) * 0.5 + 0.5, 0.0, 1.0), 2.2);
    float sssTrans = clamp(0.35 - 0.65 * ndl, 0.0, 1.0) * 0.7 + backLit * 1.35;

    vec3 orangeBase = vec3(0.80, 0.095, 0.010);
    vec3 orangeRim = vec3(0.98, 0.20, 0.022);
    vec3 albedo = mix(orangeBase, orangeRim, sstep(0.25, 1.0, uR));
    float blotch = sstep(0.58, 0.18, uR + 0.03 * sin(aRel * 19.0 + seed));
    albedo = mix(albedo, vec3(0.028, 0.006, 0.010), blotch * 0.92);
    float veinLine = 0.5 + 0.5 * sin(aRel * 148.0 + 1.2 * sin(r * 190.0));
    albedo *= (1.0 - veinLine * attV * 0.12 * sstep(0.1, 0.5, uR));

    float thickness = (0.55 + 0.75 * (1.0 - uR)) * (1.0 + 0.35 * veinLine * attV) * (1.0 + 0.8 * blotch);
    vec3 sssTint = vec3(1.0, 0.20, 0.018) * exp(-thickness * vec3(0.32, 1.95, 4.8));
    vec3 trans = sssTint * sunC * sssTrans * (1.0 - 0.78 * blotch) * 0.80;
    vec3 diff = albedo * (sunC * wrap * 0.22 * (1.0 - 0.55 * blotch) + skyAmb * 0.62);
    vec3 col = diff + trans;

    vec3 H = safeNorm(L + V);
    float rough = 0.40;
    float a2 = rough * rough * rough * rough;
    float ndh = max(dot(Nb, H), 0.0);
    float dd = ndh * ndh * (a2 - 1.0) + 1.0;
    float specD = a2 / (PI * dd * dd + 1e-4);
    float fres = 0.035 + 0.965 * spow(1.0 - clamp(dot(Nb, V), 0.0, 1.0), 5.0);
    col += sunC * min(specD, 400.0) * fres * 0.04 * max(dot(Nb, L), 0.0);
    col += skyBase(reflect(rd, Nb)) * fres * 0.05;

    float beadDensity = 0.988 - 0.022 * uRain;
    vec2 beadCell = vec2(floor(r * 900.0), floor(aRel * 230.0));
    float bh = hash12(beadCell + float(k) * 31.0);
    if (bh > beadDensity && bandAtten(0.0025, fw) > 0.1) {
        vec2 bc = fract(vec2(r * 900.0, aRel * 230.0)) - 0.5;
        if (length(bc) < 0.34) {
            vec3 bN = safeNorm(Nb + T1 * bc.x * 1.8 + T2 * bc.y * 1.8);
            col += sunC * spow(max(dot(bN, H), 0.0), 120.0) * 0.8;
        }
    }

    float foldAO = 0.88 + 0.12 * sin(23.0 * aRel + seed);
    col *= (0.74 + 0.26 * sstep(0.0, 0.35, uR)) * foldAO;
    float rimEdge = sstep(0.86, 1.0, uR);
    col += vec3(1.0, 0.36, 0.05) * rimEdge * (0.14 + 0.42 * backLit) * (1.0 - 0.6 * uSkyDark);

    float fog = 1.0 - exp(-tDist * (0.0045 + 0.010 * uRain));
    return mix(col, skyBase(safeNorm(vec3(rd.x, 0.04, rd.z))), fog);
}

// 返回 vec4(lp.xyz, matId)，matId = 0 表示未命中
vec4 tracePoppyLocal(int idx, vec3 ro, vec3 rd) {
    vec3 C = uPopCenter[idx].xyz;
    float sc = uPopParam[idx].x;
    vec3 bx = uPopBX[idx].xyz, by = uPopBY[idx].xyz, bz = uPopBZ[idx].xyz;
    vec3 oc = ro - C;
    vec3 ol = toLocalDir(oc, bx, by, bz) / sc;
    vec3 dl = toLocalDir(rd, bx, by, bz);
    vec2 sp = raySphereT(ol, dl, vec3(0.0, 0.006, 0.0), 0.034);
    if (sp.y < 0.0) return vec4(0.0);
    float t0 = max(sp.x, 0.0);
    float t1 = sp.y;
    float seed = uPopParam[idx].y;
    float t = t0;
    float rayAng = (2.0 * uTanHY / uRes.y) / max(uMagnify, 1.0);
    float eps = max(0.000035, (t0 * sc) * rayAng * 0.35);
    for (int i = 0; i < uPetSteps; i++) {
        vec3 p = ol + dl * t;
        vec2 h = mapPoppyLocal(p, seed);
        if (h.x < eps) return vec4(p, h.y);
        t += max(h.x, eps * 0.4);
        if (t > t1) break;
    }
    return vec4(0.0);
}

vec4 tracePoppyStem(vec3 ro, vec3 rd, float tMax, int idx) {
    vec3 b = uPopBase[idx].xyz;
    vec3 c = uPopCenter[idx].xyz;
    vec3 mid = (b + c) * 0.5 + vec3(sin(uPopParam[idx].y) * 0.012, 0.0, cos(uPopParam[idx].y) * 0.012);
    float bestT = tMax;
    bool found = false;
    vec3 bestN = vec3(0.0, 1.0, 0.0);
    for (int s = 0; s < uStemSegs; s++) {
        float u0 = float(s) / float(uStemSegs);
        float u1 = float(s + 1) / float(uStemSegs);
        vec3 a = mix(mix(b, mid, u0), mix(mid, c, u0), u0);
        vec3 d = mix(mix(b, mid, u1), mix(mid, c, u1), u1);
        vec3 sc = (a + d) * 0.5;
        float len = length(d - a);
        vec2 sp = raySphereT(ro, rd, sc, len * 0.55 + 0.0022);
        if (sp.y < 0.0) continue;
        float t = max(sp.x, 0.0);
        float t1 = min(sp.y, bestT);
        for (int it = 0; it < uStemSteps; it++) {
            vec3 p = ro + rd * t;
            vec3 pa = p - a, ba = d - a;
            float hseg = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
            float r = mix(0.00135, 0.00085, u0 + hseg * 0.25);
            float dist = length(pa - ba * hseg) - r;
            if (dist < 0.00008) {
                if (t < bestT) {
                    bestT = t;
                    found = true;
                    vec3 pv = pa - ba * hseg;
                    bestN = safeNorm(pv + vec3(0.0, 1e-7, 0.0));
                }
                break;
            }
            t += max(dist * 0.8, 0.00008);
            if (t > t1) break;
        }
    }
    return found ? vec4(bestN, bestT) : vec4(0.0, 0.0, 0.0, -1.0);
}

vec3 shadeStem(vec3 N, vec3 rd, float tDist) {
    vec3 L = uSunDir, V = -rd;
    vec3 sunC = sunLightColor();
    float ndl = max(dot(N, L), 0.0);
    float fuzz = spow(1.0 - clamp(dot(N, V), 0.0, 1.0), 2.5) * spow(max(dot(rd, L), 0.0) * 0.5 + 0.5, 3.0);
    vec3 albedo = vec3(0.075, 0.105, 0.045);
    vec3 col = albedo * (sunC * ndl * 0.22 + vec3(0.18, 0.21, 0.25)) + vec3(0.85, 0.75, 0.48) * fuzz * 0.30;
    float fog = 1.0 - exp(-tDist * (0.0045 + 0.010 * uRain));
    return mix(col, skyBase(safeNorm(vec3(rd.x, 0.04, rd.z))), fog);
}

// ---------------------------------------------------------------------------
// 黄色花海（2D DDA 精确网格遍历）
// ---------------------------------------------------------------------------
vec4 yellowInstance(ivec2 cell) {
    vec2 h = hash22(vec2(cell));
    vec2 h2 = hash22(vec2(cell) + 17.3);
    float fx = (float(cell.x) + 0.15 + 0.70 * h.x) * YCELL;
    float fz = (float(cell.y) + 0.15 + 0.70 * h.y) * YCELL;
    float densMask = yellowPatch(fx, fz);
    bool exists = h2.x < densMask * 0.98;
    float height = mix(0.080, 0.084, sstep(0.2, 4.0, fz)) + 0.025 * h2.x;
    float sway = (0.004 * uWindAmp + 0.007 * uGust) * sin(uTime * 2.3 + fx * 1.7 + h2.y * 10.0);
    vec3 c = vec3(fx + sway, sandHeightMacro(fx, fz) + height, fz + sway * 0.4);
    float rad = 0.019 + 0.007 * fract(h.x * 7.31);
    return vec4(c, exists ? rad : -rad);
}

float yellowSeedOf(ivec2 cell) {
    return hash22(vec2(cell) + 17.3).y * 10.0;
}

vec2 mapYellowLocal(vec3 p, float rad, float seed) {
    float r = max(length(p.xz), 1e-4);
    float ang = atan(p.z, p.x);
    float sector = 2.0 * PI / 6.0;
    float kIdx = floor((ang + PI) / sector);
    float phi = kIdx * sector - PI + 0.5 * sector + 0.20 * sin(seed + kIdx * 3.7);
    float aRel = wrapPi(ang - phi);
    float ar = aRel / 0.66;
    float u = clamp(r / rad, 0.0, 1.2);
    float ys = rad * (0.42 * u * u) + 0.0006 * u * sin(16.0 * aRel + seed);
    float edgeR = rad * (0.92 + 0.08 * cos(aRel * 3.0)) * (0.45 + 0.55 * spow(max(0.0, 1.0 - ar * ar), 0.35));
    float serr = 0.0004 * sin(aRel * 65.0 + seed);
    float dv = abs(p.y - ys) - 0.00026;
    float dr = r - edgeR + serr;
    float da = (abs(aRel) - 0.66) * max(r, 0.002);
    float dP = max(max(dv, dr), da) * 0.48;
    float cD = length(p - vec3(0.0, 0.0014, 0.0)) - rad * 0.19;
    return cD < dP ? vec2(cD, 4.0) : vec2(dP, 5.0);
}

// 倾侧矩阵（绕 X 与 Z 各倾转一定角度，返回列向量用于正逆变换）
void yellowTilt(float seed, out vec3 ax, out vec3 ay, out vec3 az) {
    float tx = 0.42 * sin(seed * 3.1);
    float tz = 0.42 * cos(seed * 4.7);
    float cx = cos(tx), sx = sin(tx);
    float cz = cos(tz), sz = sin(tz);
    // R = Rz * Rx
    ax = vec3(cz, sz * cx, sz * sx);
    ay = vec3(-sz, cz * cx, cz * sx);
    az = vec3(0.0, -sx, cx);
}

vec4 traceYellowSphere(vec3 ro, vec3 rd, vec4 inst, float seed, float tMax) {
    float rad = abs(inst.w);
    vec3 ax, ay, az;
    yellowTilt(seed, ax, ay, az);
    vec3 oc = ro - inst.xyz;
    vec3 ol = vec3(dot(oc, ax), dot(oc, ay), dot(oc, az));
    vec3 dl = vec3(dot(rd, ax), dot(rd, ay), dot(rd, az));
    vec2 sp = raySphereT(ol, dl, vec3(0.0, 0.003, 0.0), rad * 1.25);
    float t0 = max(sp.x, 0.0);
    float t1 = min(sp.y, tMax);
    if (sp.y < 0.0 || t0 >= t1) return vec4(0.0, 0.0, 0.0, -1.0);
    float t = t0;
    float eps = max(0.00006, t * (2.0 * uTanHY / uRes.y) / max(uMagnify, 1.0) * 0.35);
    for (int i = 0; i < uYMarchSteps; i++) {
        vec3 lp = ol + dl * t;
        vec2 h = mapYellowLocal(lp, rad, seed);
        if (h.x < eps) {
            float e = 0.00025;
            vec3 nl = safeNorm(vec3(
                mapYellowLocal(lp + vec3(e, 0, 0), rad, seed).x - mapYellowLocal(lp - vec3(e, 0, 0), rad, seed).x,
                mapYellowLocal(lp + vec3(0, e, 0), rad, seed).x - mapYellowLocal(lp - vec3(0, e, 0), rad, seed).x,
                mapYellowLocal(lp + vec3(0, 0, e), rad, seed).x - mapYellowLocal(lp - vec3(0, 0, e), rad, seed).x));
            vec3 nw = ax * nl.x + ay * nl.y + az * nl.z;
            return vec4(nw, t);
        }
        t += max(h.x, eps * 0.5);
        if (t > t1) break;
    }
    return vec4(0.0, 0.0, 0.0, -1.0);
}

vec4 traceYellowField(vec3 ro, vec3 rd, float tMax) {
    float rdy = abs(rd.y) < 1e-4 ? (rd.y >= 0.0 ? 1e-4 : -1e-4) : rd.y;
    float t0y = (-2.0 - ro.y) / rdy;
    float t1y = (0.58 - ro.y) / rdy;
    float t0 = max(min(t0y, t1y), 0.0);
    float t1 = min(max(t0y, t1y), min(tMax, 20.0));
    if (t0 >= t1) return vec4(0.0, 0.0, 0.0, -1.0);

    vec3 pStart = ro + rd * t0;
    ivec2 cell = ivec2(int(floor(pStart.x / YCELL)), int(floor(pStart.z / YCELL)));
    int sx = rd.x >= 0.0 ? 1 : -1;
    int sz = rd.z >= 0.0 ? 1 : -1;
    float tDeltaX = abs(rd.x) > 1e-5 ? YCELL / abs(rd.x) : 1e6;
    float tDeltaZ = abs(rd.z) > 1e-5 ? YCELL / abs(rd.z) : 1e6;
    float tx = abs(rd.x) > 1e-5 ? ((rd.x > 0.0 ? float(cell.x + 1) : float(cell.x)) * YCELL - pStart.x) / rd.x : 1e6;
    float tz = abs(rd.z) > 1e-5 ? ((rd.z > 0.0 ? float(cell.y + 1) : float(cell.y)) * YCELL - pStart.z) / rd.z : 1e6;
    tx = max(tx, 0.0);
    tz = max(tz, 0.0);

    float tBest = tMax;
    vec3 nBest = vec3(0.0, 1.0, 0.0);
    bool found = false;
    float tCur = t0;

    for (int it = 0; it < uDdaSteps; it++) {
        if (tCur > tBest || tCur > t1 || (tCur - t0) > 9.0) break;
        vec4 inst = yellowInstance(cell);
        if (inst.w > 0.0) {
            vec4 yh = traceYellowSphere(ro, rd, inst, yellowSeedOf(cell), tBest);
            if (yh.w > 0.0 && yh.w < tBest) {
                tBest = yh.w;
                nBest = yh.xyz;
                found = true;
            }
        }
        float tNextRel = min(tx, tz);
        tCur = t0 + tNextRel;
        if (tx < tz) {
            cell.x += sx;
            tx += tDeltaX;
        } else {
            cell.y += sz;
            tz += tDeltaZ;
        }
    }
    return found ? vec4(nBest, tBest) : vec4(0.0, 0.0, 0.0, -1.0);
}

// ---------------------------------------------------------------------------
// 水滴：泪滴隐式面 + 精确菲涅尔 + Snell 折射 (IOR=1.333)
// ---------------------------------------------------------------------------
float dropShapeF(vec3 p, vec4 dPos, vec3 dScale, float rad) {
    vec3 q = (p - dPos.xyz) / (rad * dScale);
    float neck = 1.0 - 0.08 * sstep(0.0, 1.0, q.y);
    q.xz /= neck;
    return length(q) - 1.0;
}
vec3 dropNormal(vec3 p, vec4 dPos, vec3 dScale, float rad) {
    float e = rad * 0.015;
    return safeNorm(vec3(
        dropShapeF(p + vec3(e, 0, 0), dPos, dScale, rad) - dropShapeF(p - vec3(e, 0, 0), dPos, dScale, rad),
        dropShapeF(p + vec3(0, e, 0), dPos, dScale, rad) - dropShapeF(p - vec3(0, e, 0), dPos, dScale, rad),
        dropShapeF(p + vec3(0, 0, e), dPos, dScale, rad) - dropShapeF(p - vec3(0, 0, e), dPos, dScale, rad)));
}
float traceDroplet(vec3 ro, vec3 rd, vec4 dPos, vec3 dScale, float rad) {
    if (rad < 1e-5) return -1.0;
    vec2 sp = raySphereT(ro, rd, dPos.xyz, rad * 1.35 * max(dScale.x, dScale.y));
    float t0 = max(sp.x, 0.0);
    float t1 = sp.y;
    if (sp.y < 0.0 || t0 >= t1) return -1.0;
    float prevT = t0;
    float prevF = dropShapeF(ro + rd * t0, dPos, dScale, rad);
    if (prevF < 0.0) return t0;
    for (int i = 1; i <= 20; i++) {
        float t = mix(t0, t1, float(i) / 20.0);
        float f = dropShapeF(ro + rd * t, dPos, dScale, rad);
        if (f < 0.0 && prevF >= 0.0) {
            float a = prevT, b = t;
            for (int j = 0; j < 6; j++) {
                float m = 0.5 * (a + b);
                if (dropShapeF(ro + rd * m, dPos, dScale, rad) < 0.0) b = m; else a = m;
            }
            return 0.5 * (a + b);
        }
        prevT = t;
        prevF = f;
    }
    return -1.0;
}
float exitDropletT(vec3 P, vec3 T1, vec4 dPos, vec3 dScale, float rad) {
    float t = rad * 0.25;
    float tMax = rad * 3.2;
    float prevT = 0.00001;
    for (int i = 0; i < 24; i++) {
        float f = dropShapeF(P + T1 * t, dPos, dScale, rad);
        if (f > 0.0) {
            float a = prevT, b = t;
            for (int j = 0; j < 6; j++) {
                float m = 0.5 * (a + b);
                if (dropShapeF(P + T1 * m, dPos, dScale, rad) < 0.0) a = m; else b = m;
            }
            return 0.5 * (a + b);
        }
        prevT = t;
        t = min(t + rad * 0.13, tMax);
        if (t >= tMax) break;
    }
    return rad * 1.4;
}

vec3 traceRefractedWorld(vec3 ro, vec3 rd) {
    float tBest = 1e6;
    vec3 col = vec3(0.0);
    bool hitAny = false;

    float tSea = rd.y < -1e-4 ? (SEA_Y - ro.y) / rd.y : 1e6;
    float tSand = traceSand(ro, rd, min(tSea, 90.0));
    if (tSand < 0.0) tSand = 1e6;

    vec4 yh = traceYellowField(ro, rd, min(tSand, tSea));
    float tYel = yh.w > 0.0 ? yh.w : 1e6;

    float tPop = 1e6, matP = 0.0;
    vec3 lpP = vec3(0.0);
    int popP = -1;
    int limP = min(uNumPops, 7);
    for (int k = 0; k < limP; k++) {
        vec4 ph = tracePoppyLocal(k, ro, rd);
        if (ph.w > 0.0) {
            vec3 Pw = uPopCenter[k].xyz + toWorldDir(ph.xyz, uPopBX[k].xyz, uPopBY[k].xyz, uPopBZ[k].xyz) * uPopParam[k].x;
            float tr = length(Pw - ro);
            if (tr < tPop && tr < min(min(tSand, tSea), min(tYel, tPop))) {
                tPop = tr;
                lpP = ph.xyz;
                matP = ph.w;
                popP = k;
            }
        }
    }

    float tObjMin = min(min(tSand, tSea), min(tYel, tPop));
    if (tYel < min(tSand, tSea) && tYel < tPop) {
        tBest = tYel;
        col = yellowFlowerColor(yh.xyz, rd, tYel);
        hitAny = true;
    } else if (tSand < tSea && tSand < tPop) {
        tBest = tSand;
        col = shadeWetSand(ro + rd * tSand, rd, tSand);
        hitAny = true;
    } else if (tPop < 1e5) {
        tBest = tPop;
        vec3 bw = uPopBX[popP].xyz, by = uPopBY[popP].xyz, bz = uPopBZ[popP].xyz;
        float seed = uPopParam[popP].y;
        vec3 Pw = uPopCenter[popP].xyz + toWorldDir(lpP, bw, by, bz) * uPopParam[popP].x;
        if (matP >= 1.5 && matP < 2.5) {
            col = vec3(0.10, 0.14, 0.09) * (0.6 + max(dot(rd, uSunDir), 0.0));
        } else if (matP >= 3.0) {
            col = vec3(0.06, 0.035, 0.06);
        } else {
            vec4 pi = dominantPetal(lpP, seed);
            vec3 Nw = safeNorm(toWorldDir(poppyLocalNormal(lpP, seed, 0.00018), bw, by, bz));
            float fw = tPop * (2.0 * uTanHY / uRes.y) / max(uMagnify, 1.0);
            col = shadePetalSurface(Nw, rd, int(pi.w + 0.5), pi.x, pi.y, pi.z, seed, fw, tPop, bw, by, bz);
        }
        hitAny = true;
    }

    if (tSea < tBest) {
        tBest = tSea;
        col = shadeOcean(ro, rd, tSea, false);
        hitAny = true;
    }
    vec4 st = traceStacks(ro, rd, tBest);
    if (st.w > 0.0 && st.w < tBest) {
        col = st.rgb;
        tBest = st.w;
        hitAny = true;
    }
    if (!hitAny) col = skyRadiance(rd, false);
    return col;
}

vec4 shadeDroplet(vec3 ro, vec3 rd, vec4 dPos, vec3 dScale, float rad, float zCenter, float bfd, float tHit) {
    vec3 P = ro + rd * tHit;
    vec3 N = dropNormal(P, dPos, dScale, rad);
    float rip = sin((P.x - dPos.x) * 2600.0 + uTime * 31.0) * sin((P.y - dPos.y) * 2300.0 - uTime * 27.0);
    N = safeNorm(N + rip * 0.008 * min(uGust, 2.0));

    float cosI = clamp(dot(N, -rd), 0.0, 1.0);
    float eta = 1.0 / 1.333;
    float sinT2 = eta * eta * (1.0 - cosI * cosI);
    float cosT = sqrt(max(0.0, 1.0 - sinT2));
    float rs = (eta * cosI - cosT) / (eta * cosI + cosT + 1e-6);
    float rp = (cosI - eta * cosT) / (cosI + eta * cosT + 1e-6);
    float F = 0.5 * (rs * rs + rp * rp);

    vec3 R = reflect(rd, N);
    vec3 reflCol = skyRadiance(R, false);
    if (R.y < 0.05) {
        reflCol = mix(reflCol, vec3(0.42, 0.26, 0.05) * (1.0 - 0.4 * uSkyDark), sstep(0.05, -0.25, R.y) * 0.45);
    }
    vec3 H = safeNorm(uSunDir - rd);
    float specSun = spow(max(dot(N, H), 0.0), 1200.0) * 40.0 + spow(max(dot(N, H), 0.0), 180.0) * 1.5;
    reflCol += vec3(1.0, 0.78, 0.48) * specSun * (1.0 - 0.6 * uSkyDark);

    vec3 tIn = refract(rd, N, eta);
    if (dot(tIn, tIn) < 0.5) tIn = rd;
    float lenIn = exitDropletT(P, tIn, dPos, dScale, rad);
    vec3 Q = P + tIn * lenIn;
    vec3 Nq = dropNormal(Q, dPos, dScale, rad);
    vec3 tOut = refract(tIn, -Nq, 1.333);
    vec3 refrCol;
    if (dot(tOut, tOut) > 0.01) {
        refrCol = traceRefractedWorld(Q + tOut * 0.0002, safeNorm(tOut));
    } else {
        refrCol = traceRefractedWorld(Q, reflect(tIn, Nq));
    }
    vec3 col = mix(refrCol, reflCol, F);
    return vec4(max(col, vec3(0.0)), zCenter + bfd);
}

void main() {
    vec2 ndcScreen = v_uv * 2.0 - 1.0;
    vec2 ndc = uMagCenter + ndcScreen / uMagnify;
    vec3 rd = safeNorm(uCamFwd + ndc.x * uTanHX * uCamRight + ndc.y * uTanHY * uCamUp);
    vec3 ro = uCamPos;

    vec4 env = textureLod(uEnvTex, v_uv, 0.0);
    vec3 col = env.rgb;
    float zCur = env.a; // 视线方向深度
    float zDof = zCur;
    float rayAng = (2.0 * uTanHY / uRes.y) / max(uMagnify, 1.0);

    // 1. 橙色虞美人（花头 + 花茎）
    float bestObjZ = zCur;
    int kind = 0; // 0=env, 1=poppy, 2=stem, 3=yellow
    int bestK = -1;
    vec3 lpBest = vec3(0.0);
    float matBest = 0.0, seedBest = 0.0, tBestWorld = 1e6;
    vec3 nBest = vec3(0.0, 1.0, 0.0);

    for (int k = 0; k < uNumPops; k++) {
        vec4 ph = tracePoppyLocal(k, ro, rd);
        if (ph.w > 0.0) {
            vec3 bw = uPopBX[k].xyz, by = uPopBY[k].xyz, bz = uPopBZ[k].xyz;
            vec3 Pw = uPopCenter[k].xyz + toWorldDir(ph.xyz, bw, by, bz) * uPopParam[k].x;
            float zv = dot(Pw - ro, uCamFwd);
            if (zv < bestObjZ) {
                bestObjZ = zv;
                kind = 1;
                bestK = k;
                lpBest = ph.xyz;
                matBest = ph.w;
                seedBest = uPopParam[k].y;
                tBestWorld = length(Pw - ro);
            }
        }
        vec3 bc = (uPopBase[k].xyz + uPopCenter[k].xyz) * 0.5;
        float br = length(uPopCenter[k].xyz - uPopBase[k].xyz) * 0.55 + 0.02;
        vec2 sp = raySphereT(ro, rd, bc, br);
        if (sp.y >= 0.0) {
            float limT = (bestObjZ * 1.05 + 0.01);
            vec4 st = tracePoppyStem(ro, rd, limT / max(dot(rd, uCamFwd), 0.3), k);
            if (st.w > 0.0) {
                float zv = st.w * dot(rd, uCamFwd);
                if (zv < bestObjZ) {
                    bestObjZ = zv;
                    kind = 2;
                    bestK = k;
                    nBest = st.xyz;
                    tBestWorld = st.w;
                }
            }
        }
    }

    // 2. 黄色花海三维实例
    float tMaxY = min(bestObjZ / max(dot(rd, uCamFwd), 0.3) + 0.05, 22.0);
    vec4 yh = traceYellowField(ro, rd, tMaxY);
    if (yh.w > 0.0) {
        float zv = yh.w * dot(rd, uCamFwd);
        if (zv < bestObjZ) {
            bestObjZ = zv;
            kind = 3;
            nBest = yh.xyz;
            tBestWorld = yh.w;
        }
    }

    if (kind == 1) {
        vec3 bw = uPopBX[bestK].xyz, by = uPopBY[bestK].xyz, bz = uPopBZ[bestK].xyz;
        if (matBest >= 1.5 && matBest < 2.5) {
            vec3 Nw = safeNorm(toWorldDir(poppyLocalNormal(lpBest, seedBest, 0.0002), bw, by, bz));
            float ndl = max(dot(Nw, uSunDir), 0.0);
            vec2 qxz = lpBest.xz;
            float ang = atan(qxz.y, qxz.x);
            float starRibs = spow(abs(cos(ang * 7.0)), 6.0) * sstep(0.0035, 0.001, length(qxz));
            vec3 alb = mix(vec3(0.11, 0.15, 0.10), vec3(0.40, 0.42, 0.32), starRibs);
            col = alb * (sunLightColor() * ndl * 0.20 + vec3(0.35, 0.40, 0.48));
            col = mix(col, skyBase(safeNorm(vec3(rd.x, 0.04, rd.z))), 1.0 - exp(-tBestWorld * 0.005));
        } else if (matBest >= 3.0) {
            vec3 Nw = safeNorm(toWorldDir(poppyLocalNormal(lpBest, seedBest, 0.0002), bw, by, bz));
            float ndl = max(dot(Nw, uSunDir), 0.0);
            float pollen = sstep(0.6, 1.0, sin(atan(lpBest.z, lpBest.x) * 88.0)) * sstep(0.0045, 0.006, lpBest.y);
            vec3 alb = mix(vec3(0.045, 0.025, 0.05), vec3(0.62, 0.50, 0.28), pollen * 0.75);
            col = alb * (sunLightColor() * ndl * 0.28 + vec3(0.38, 0.42, 0.50));
        } else {
            vec4 pi = dominantPetal(lpBest, seedBest);
            vec3 Nw = safeNorm(toWorldDir(poppyLocalNormal(lpBest, seedBest, 0.00014), bw, by, bz));
            float fw = tBestWorld * rayAng * 1.4;
            col = shadePetalSurface(Nw, rd, int(pi.w + 0.5), pi.x, pi.y, pi.z, seedBest, fw, tBestWorld, bw, by, bz);
        }
        zDof = bestObjZ;
        zCur = bestObjZ;
    } else if (kind == 2) {
        col = shadeStem(nBest, rd, tBestWorld);
        zDof = bestObjZ;
        zCur = bestObjZ;
    } else if (kind == 3) {
        col = yellowFlowerColor(nBest, rd, tBestWorld);
        zDof = bestObjZ;
        zCur = bestObjZ;
    }

    // 3. 两颗水滴
    float tD0 = traceDroplet(ro, rd, uDrop0Pos, uDrop0Scale, uDrop0Pos.w);
    float tD1 = traceDroplet(ro, rd, uDrop1Pos, uDrop1Scale, uDrop1Pos.w);
    float tD = 1e6;
    int which = -1;
    if (tD0 > 0.0) { tD = tD0; which = 0; }
    if (tD1 > 0.0 && tD1 < tD) { tD = tD1; which = 1; }
    if (which >= 0) {
        float zv = tD * dot(rd, uCamFwd);
        if (zv < zCur + 0.0035) {
            vec4 dc = which == 0
                ? shadeDroplet(ro, rd, uDrop0Pos, uDrop0Scale, uDrop0Pos.w, uDrop0Zc, uDrop0BFD, tD)
                : shadeDroplet(ro, rd, uDrop1Pos, uDrop1Scale, uDrop1Pos.w, uDrop1Zc, uDrop1BFD, tD);
            col = dc.rgb;
            zDof = dc.a;
        }
    }

    // 4. 高潮雨丝
    if (uRain > 0.01) {
        float rainAcc = 0.0;
        for (int layer = 0; layer < 2; layer++) {
            float dist = layer == 0 ? 0.65 : 1.55;
            vec3 p = ro + rd * (dist / max(dot(rd, uCamFwd), 0.2));
            float lx = dot(p - ro, uCamRight);
            float ly = dot(p - ro, uCamUp);
            vec2 rp = vec2(lx * (layer == 0 ? 210.0 : 130.0), (ly + uTime * (2.8 + 1.2 * float(layer))) * (layer == 0 ? 16.0 : 10.0));
            vec2 cell = floor(rp);
            vec2 f = fract(rp);
            float h = hash12(cell + float(layer) * 57.0);
            if (h > 0.968) {
                float streak = sstep(0.14, 0.0, abs(f.x - 0.5)) * sstep(0.0, 0.25, f.y) * sstep(1.0, 0.55, f.y);
                rainAcc += streak * uRain * 0.12;
            }
        }
        col += vec3(0.85, 0.80, 0.70) * rainAcc * (0.5 + 0.8 * uShaft);
    }

    if (any(isnan(col)) || any(isinf(col))) col = vec3(0.0);
    if (isnan(zDof) || isinf(zDof)) zDof = 5.0;
    outColor = vec4(clamp(col, vec3(0.0), vec3(60000.0)), clamp(zDof, 0.1, 8000.0));
}
