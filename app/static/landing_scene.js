/**
 * KallpaCOER 3D — Escena Cinematográfica de la Cordillera Blanca (Three.js r187)
 *
 * Motor WebGL offline con relieve SRTM bicúbico (70×35 → 240×120) esculpido
 * con aristas y circos glaciares multifractales, sombreado alpino luminoso
 * con alpenglow y sombras azul cobalto (cero negros empastados, cero neón),
 * cielo andino con cirros procedurales, mar de nubes en el Callejón de Huaylas,
 * 540 líneas de viento con código de velocidad, 220 pavesas térmicas sobre focos
 * IFIA reales, curvas topográficas de 500 m y morphing continuo en 8 capítulos.
 */

import * as THREE from 'three';
import { OrbitControls } from '/static/vendor/OrbitControls.js';

// ── Constantes de escala geográfica (consistentes con app.js: r=0 Sur, c=0 Oeste) ──
const GRID_ROWS = 70;
const GRID_COLS = 35;
const HI_ROWS = 240;
const HI_COLS = 120;
const SCALE_X = 0.82;
const SCALE_Z = 0.82;
const ELEV_SCALE = 0.00192;   // 5,782 m -> 11.10 u (silueta monumental de alta montaña)
const SKIRT_BASE_Y = -1.35;
const GFS_BLOCK_CELLS = 9;    // 9 × 3 km = 27 km por bloque GFS
const WIND_COUNT = 540;
const WIND_SEGMENTS = 4;      // 4 segmentos por estela aerodinámica curva
const MOTE_COUNT = 200;       // 200 motas alpinas de nieve/escarcha reactivas al scroll
const EMBER_COUNT = 220;      // 220 partículas térmicas emergiendo sobre focos reales IFIA >= 60

// 8 capítulos técnicos: [Hero, Problemática 27km, Impacto Dual, Arquitectura FiLM,
//                        Física 3km, Validación 00 UTC, Despacho COER, Impacto Áncash]
const STAGE_BOUNDS = [0.11, 0.23, 0.36, 0.50, 0.63, 0.76, 0.88];

// ── Utilidades matemáticas puras ───────────────────────────────────────────
function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function smoothstep(edge0, edge1, x) {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

function catmullRom1D(p0, p1, p2, p3, t) {
  const t2 = t * t;
  const t3 = t2 * t;
  return 0.5 * (
    (2 * p1) +
    (-p0 + p2) * t +
    (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
    (-p0 + 3 * p1 - 3 * p2 + p3) * t3
  );
}

function sampleBicubic(grid, rows, cols, r, c) {
  const r0 = Math.floor(r);
  const c0 = Math.floor(c);
  const fr = r - r0;
  const fc = c - c0;

  let v0 = 0, v1 = 0, v2 = 0, v3 = 0;
  for (let j = -1; j <= 2; j++) {
    const rr = clamp(r0 + j, 0, rows - 1);
    const row = grid[rr];
    const s0 = row[clamp(c0 - 1, 0, cols - 1)];
    const s1 = row[clamp(c0, 0, cols - 1)];
    const s2 = row[clamp(c0 + 1, 0, cols - 1)];
    const s3 = row[clamp(c0 + 2, 0, cols - 1)];
    const val = catmullRom1D(s0, s1, s2, s3, fc);
    if (j === -1) v0 = val;
    else if (j === 0) v1 = val;
    else if (j === 1) v2 = val;
    else v3 = val;
  }
  return catmullRom1D(v0, v1, v2, v3, fr);
}

function sampleBilinear2D(grid, rows, cols, r, c) {
  const cr = clamp(r, 0, rows - 1);
  const cc = clamp(c, 0, cols - 1);
  const r0 = Math.floor(cr);
  const c0 = Math.floor(cc);
  const r1 = Math.min(rows - 1, r0 + 1);
  const c1 = Math.min(cols - 1, c0 + 1);
  const fr = cr - r0;
  const fc = cc - c0;
  const a = grid[r0][c0] * (1 - fc) + grid[r0][c1] * fc;
  const b = grid[r1][c0] * (1 - fc) + grid[r1][c1] * fc;
  return a * (1 - fr) + b * fr;
}

// Ruido determinista multifractal para aristas y circos alpinos (Everest-grade sharpness)
function hash2D(ix, iy) {
  let n = Math.imul(ix, 374761393) + Math.imul(iy, 668265263);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

function valueNoise2D(x, y) {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const n00 = hash2D(ix, iy);
  const n10 = hash2D(ix + 1, iy);
  const n01 = hash2D(ix, iy + 1);
  const n11 = hash2D(ix + 1, iy + 1);
  return lerp(lerp(n00, n10, ux), lerp(n01, n11, ux), uy);
}

function ridgedAreteFbm(x, y, octaves = 5) {
  let sum = 0;
  let amp = 0.56;
  let weight = 1.0;
  let px = x;
  let py = y;
  for (let i = 0; i < octaves; i++) {
    const n = valueNoise2D(px + 19.3 * i, py - 13.7 * i);
    // Aristas agudas estilo cuchilla glaciar: (1 - |2n - 1|)^2.15
    let r = 1.0 - Math.abs(n * 2.0 - 1.0);
    r = Math.pow(r, 2.15) * weight;
    weight = clamp01(0.28 + r * 1.55);
    sum += r * amp;
    // Rotación 37° por octava para evitar ejes alineados a la grilla
    const nx = (px * 0.80 - py * 0.60) * 2.09;
    const ny = (px * 0.60 + py * 0.80) * 2.09;
    px = nx;
    py = ny;
    amp *= 0.49;
  }
  return clamp((sum - 0.34) * 2.15, -1.0, 1.0);
}

// ── Claves de atmósfera e iluminación a lo largo de p ∈ [0, 1] (8 capítulos) ──
// Sombras luminosas azul pizarra/cobalto, alpenglow cálido y cielo andino limpio
const ATMO_KEYFRAMES = [
  {
    // Ch 1 · Hero Alpino (Cénit azul andino profundo -> horizonte alpenglow champán)
    p: 0.00,
    zenith: new THREE.Color('#061A3B'),
    midSky: new THREE.Color('#27558A'),
    horizon: new THREE.Color('#E3CCA2'),
    ground: new THREE.Color('#395370'),
    fog: new THREE.Color('#8BA2B8'),
    fogDensity: 0.0040,
    sunDir: new THREE.Vector3(0.84, 0.27, -0.34).normalize(),
    sunColor: new THREE.Color('#FFE8BE'),
    sunIntensity: 1.72,
    skyAmbient: new THREE.Color('#8AB4DE'),
    groundAmbient: new THREE.Color('#476280'),
    rimColor: new THREE.Color('#A8CCF0'),
    rimIntensity: 0.56,
    mistColor: new THREE.Color('#F2ECE0'),
    mistOpacity: 0.48,
    starOpacity: 0.0,
    sunGlow: 0.88,
    alpenglow: 0.72,
    cirrusOpacity: 0.32,
  },
  {
    // Ch 2 · Problemática GFS 27 km (Gris pizarra frío que contrasta los bloques gruesos)
    p: 0.17,
    zenith: new THREE.Color('#08172E'),
    midSky: new THREE.Color('#254469'),
    horizon: new THREE.Color('#8FA4B8'),
    ground: new THREE.Color('#2A3E54'),
    fog: new THREE.Color('#576D84'),
    fogDensity: 0.0054,
    sunDir: new THREE.Vector3(-0.34, 0.60, 0.48).normalize(),
    sunColor: new THREE.Color('#D4E4F5'),
    sunIntensity: 1.38,
    skyAmbient: new THREE.Color('#7496BA'),
    groundAmbient: new THREE.Color('#3B516A'),
    rimColor: new THREE.Color('#8FB0D4'),
    rimIntensity: 0.42,
    mistColor: new THREE.Color('#AEBFD1'),
    mistOpacity: 0.34,
    starOpacity: 0.04,
    sunGlow: 0.28,
    alpenglow: 0.10,
    cirrusOpacity: 0.22,
  },
  {
    // Ch 3a · Impacto Dual — Helada de madrugada (azul glaciar nítido y cristalino)
    p: 0.275,
    zenith: new THREE.Color('#051126'),
    midSky: new THREE.Color('#133461'),
    horizon: new THREE.Color('#588BC2'),
    ground: new THREE.Color('#203857'),
    fog: new THREE.Color('#33567D'),
    fogDensity: 0.0049,
    sunDir: new THREE.Vector3(0.38, 0.44, -0.64).normalize(),
    sunColor: new THREE.Color('#B5DBFF'),
    sunIntensity: 1.34,
    skyAmbient: new THREE.Color('#6493C9'),
    groundAmbient: new THREE.Color('#324E70'),
    rimColor: new THREE.Color('#8CC2F5'),
    rimIntensity: 0.56,
    mistColor: new THREE.Color('#96BDE3'),
    mistOpacity: 0.30,
    starOpacity: 0.38,
    sunGlow: 0.32,
    alpenglow: 0.05,
    cirrusOpacity: 0.16,
  },
  {
    // Ch 3b · Impacto Dual — Incendio vespertino (tarde seca ámbar cálido)
    p: 0.345,
    zenith: new THREE.Color('#111829'),
    midSky: new THREE.Color('#4A3B42'),
    horizon: new THREE.Color('#DE9862'),
    ground: new THREE.Color('#3A3138'),
    fog: new THREE.Color('#7A5C4B'),
    fogDensity: 0.0052,
    sunDir: new THREE.Vector3(-0.72, 0.26, 0.44).normalize(),
    sunColor: new THREE.Color('#FFBA7A'),
    sunIntensity: 1.62,
    skyAmbient: new THREE.Color('#997A6D'),
    groundAmbient: new THREE.Color('#473E49'),
    rimColor: new THREE.Color('#B5959E'),
    rimIntensity: 0.42,
    mistColor: new THREE.Color('#DEC0A0'),
    mistOpacity: 0.28,
    starOpacity: 0.02,
    sunGlow: 0.72,
    alpenglow: 0.58,
    cirrusOpacity: 0.28,
  },
  {
    // Ch 4 · Arquitectura IA FiLM 3 km (Claridad alpina de alta precisión)
    p: 0.43,
    zenith: new THREE.Color('#071B3B'),
    midSky: new THREE.Color('#275587'),
    horizon: new THREE.Color('#C4D4E3'),
    ground: new THREE.Color('#314B68'),
    fog: new THREE.Color('#6E8BA8'),
    fogDensity: 0.0038,
    sunDir: new THREE.Vector3(0.56, 0.62, 0.36).normalize(),
    sunColor: new THREE.Color('#FFF5E6'),
    sunIntensity: 1.72,
    skyAmbient: new THREE.Color('#87B0DB'),
    groundAmbient: new THREE.Color('#425D7A'),
    rimColor: new THREE.Color('#B0D2F5'),
    rimIntensity: 0.48,
    mistColor: new THREE.Color('#D6E3F0'),
    mistOpacity: 0.18,
    starOpacity: 0.0,
    sunGlow: 0.46,
    alpenglow: 0.22,
    cirrusOpacity: 0.26,
  },
  {
    // Ch 5 · Física Acoplada 3 km (Vientos + curvas 500 m sobre Llanganuco y Callejón)
    p: 0.565,
    zenith: new THREE.Color('#081933'),
    midSky: new THREE.Color('#234A73'),
    horizon: new THREE.Color('#D4BA96'),
    ground: new THREE.Color('#2E445E'),
    fog: new THREE.Color('#667D94'),
    fogDensity: 0.0040,
    sunDir: new THREE.Vector3(0.74, 0.42, 0.28).normalize(),
    sunColor: new THREE.Color('#FCE6C2'),
    sunIntensity: 1.66,
    skyAmbient: new THREE.Color('#80A6CE'),
    groundAmbient: new THREE.Color('#405872'),
    rimColor: new THREE.Color('#A6C7E8'),
    rimIntensity: 0.46,
    mistColor: new THREE.Color('#E3DCD0'),
    mistOpacity: 0.20,
    starOpacity: 0.0,
    sunGlow: 0.55,
    alpenglow: 0.42,
    cirrusOpacity: 0.28,
  },
  {
    // Ch 6 · Validación & Hallazgo 00 UTC (Crepúsculo científico azul pizarra limpio)
    p: 0.695,
    zenith: new THREE.Color('#061329'),
    midSky: new THREE.Color('#193860'),
    horizon: new THREE.Color('#7FA0BF'),
    ground: new THREE.Color('#233852'),
    fog: new THREE.Color('#435F7D'),
    fogDensity: 0.0045,
    sunDir: new THREE.Vector3(-0.46, 0.48, -0.56).normalize(),
    sunColor: new THREE.Color('#CBE2FA'),
    sunIntensity: 1.42,
    skyAmbient: new THREE.Color('#6F96C2'),
    groundAmbient: new THREE.Color('#344E6B'),
    rimColor: new THREE.Color('#95BCE3'),
    rimIntensity: 0.50,
    mistColor: new THREE.Color('#A8C2DC'),
    mistOpacity: 0.22,
    starOpacity: 0.24,
    sunGlow: 0.34,
    alpenglow: 0.14,
    cirrusOpacity: 0.20,
  },
  {
    // Ch 7 · Despacho Operativo COER / SERNANP (Crepúsculo táctico dorado en Huaraz)
    p: 0.82,
    zenith: new THREE.Color('#07152B'),
    midSky: new THREE.Color('#1F3E63'),
    horizon: new THREE.Color('#C4AF8E'),
    ground: new THREE.Color('#263B52'),
    fog: new THREE.Color('#4A5F75'),
    fogDensity: 0.0045,
    sunDir: new THREE.Vector3(0.66, 0.34, -0.44).normalize(),
    sunColor: new THREE.Color('#F5DAAB'),
    sunIntensity: 1.50,
    skyAmbient: new THREE.Color('#6D8EB3'),
    groundAmbient: new THREE.Color('#364D66'),
    rimColor: new THREE.Color('#98B9DC'),
    rimIntensity: 0.46,
    mistColor: new THREE.Color('#CBC3B4'),
    mistOpacity: 0.22,
    starOpacity: 0.14,
    sunGlow: 0.52,
    alpenglow: 0.45,
    cirrusOpacity: 0.24,
  },
  {
    // Ch 8 · Impacto Áncash — Amanecer orbital dorado sobre Alpamayo y Huascarán
    p: 1.00,
    zenith: new THREE.Color('#061A3B'),
    midSky: new THREE.Color('#29588B'),
    horizon: new THREE.Color('#ECD3A3'),
    ground: new THREE.Color('#3B5673'),
    fog: new THREE.Color('#8DA3B8'),
    fogDensity: 0.0039,
    sunDir: new THREE.Vector3(0.84, 0.24, 0.36).normalize(),
    sunColor: new THREE.Color('#FFE4B3'),
    sunIntensity: 1.78,
    skyAmbient: new THREE.Color('#8AB4DE'),
    groundAmbient: new THREE.Color('#476280'),
    rimColor: new THREE.Color('#B5D4F2'),
    rimIntensity: 0.56,
    mistColor: new THREE.Color('#F5EBD6'),
    mistOpacity: 0.46,
    starOpacity: 0.0,
    sunGlow: 0.92,
    alpenglow: 0.82,
    cirrusOpacity: 0.34,
  },
];

// ── Función GLSL compartida de cielo continuo (CERO costura en dir.y = 0) ───
const SKY_SAMPLE_GLSL = /* glsl */ `
  vec3 sampleContinuousSky(
    vec3 dir,
    vec3 zenithCol,
    vec3 midSkyCol,
    vec3 horizonCol,
    vec3 groundCol,
    vec3 sunDir,
    vec3 sunCol,
    float sunGlow
  ) {
    float y = dir.y;
    float tGroundToHoriz = smoothstep(-0.22, 0.025, y);
    float tHorizToMid    = smoothstep(-0.03, 0.28, y);
    float tMidToZenith   = smoothstep(0.14, 0.66, y);

    vec3 col = mix(groundCol, horizonCol, tGroundToHoriz);
    col = mix(col, midSkyCol, tHorizToMid);
    col = mix(col, zenithCol, tMidToZenith);

    // Banda atmosférica luminosa en el horizonte andino
    float horizBelt = exp(-pow((y - 0.012) * 6.0, 2.0));
    col = mix(col, horizonCol, horizBelt * 0.34);

    // Dispersión Mie solar contenida y cinematográfica
    float sunCos = max(dot(dir, normalize(sunDir)), 0.0);
    float wideScatter = pow(sunCos, 3.6) * 0.38 * sunGlow * (0.44 + 0.56 * horizBelt);
    float tightHalo   = pow(sunCos, 42.0) * 0.48 * sunGlow;
    col += sunCol * (wideScatter + tightHalo);
    return col;
  }
`;

// ── Shaders GLSL ───────────────────────────────────────────────────────────

const SKY_VERTEX_SHADER = /* glsl */ `
  varying vec3 vLocalDir;
  void main() {
    vLocalDir = normalize(position);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const SKY_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uZenithColor;
  uniform vec3 uMidSkyColor;
  uniform vec3 uHorizonColor;
  uniform vec3 uGroundColor;
  uniform vec3 uSunDir;
  uniform vec3 uSunColor;
  uniform float uSunGlow;
  uniform float uStarOpacity;
  uniform float uCirrusOpacity;
  uniform float uTime;

  varying vec3 vLocalDir;

  ${SKY_SAMPLE_GLSL}

  float hash21(vec2 p) {
    p = fract(p * vec2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
  }

  float vnoise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
      mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
      u.y
    );
  }

  float cirrusFbm(vec2 p) {
    float s = 0.0;
    float a = 0.52;
    mat2 rot = mat2(0.84, -0.54, 0.54, 0.84);
    for (int i = 0; i < 4; i++) {
      s += vnoise2(p) * a;
      p = rot * p * 2.15 + vec2(7.3, -4.1);
      a *= 0.48;
    }
    return s;
  }

  float hash31(vec3 p) {
    p = fract(p * vec3(443.8975, 397.2973, 491.1871));
    p += dot(p, p.yxz + 19.19);
    return fract((p.x + p.y) * p.z);
  }

  void main() {
    vec3 dir = normalize(vLocalDir);
    vec3 skyCol = sampleContinuousSky(
      dir,
      uZenithColor,
      uMidSkyColor,
      uHorizonColor,
      uGroundColor,
      uSunDir,
      uSunColor,
      uSunGlow
    );

    // Cirros suaves de gran altitud (> 6,500 m) bañados por luz solar andina
    if (uCirrusOpacity > 0.01 && dir.y > 0.03) {
      vec2 skyPlane = dir.xz / (dir.y + 0.24);
      vec2 stretched = vec2(skyPlane.x * 0.55 + uTime * 0.0045, skyPlane.y * 1.45 - uTime * 0.002);
      float cBase = cirrusFbm(stretched * 1.1);
      float cStreak = cirrusFbm(stretched * vec2(2.6, 0.95) + vec2(cBase * 1.2, -cBase * 0.5));
      float cirrus = smoothstep(0.50, 0.86, cBase * 0.55 + cStreak * 0.55);
      float altMask = smoothstep(0.03, 0.16, dir.y) * (1.0 - smoothstep(0.58, 0.92, dir.y));
      float sunWarm = pow(max(dot(dir, normalize(uSunDir)), 0.0), 2.5);
      vec3 cirrusCol = mix(uHorizonColor * 1.05, uSunColor * 1.15, 0.38 + 0.52 * sunWarm);
      skyCol = mix(skyCol, cirrusCol, cirrus * altMask * uCirrusOpacity);
    }

    // Disco solar discreto
    float sunCos = max(dot(dir, normalize(uSunDir)), 0.0);
    float solarDisc = smoothstep(0.9987, 0.9997, sunCos) * smoothstep(-0.02, 0.04, dir.y) * 1.05 * uSunGlow;
    skyCol += uSunColor * solarDisc;

    // Estrellas alpinas limpias en capítulos nocturnos / crepúsculo
    if (uStarOpacity > 0.01 && dir.y > 0.14) {
      vec3 cell = floor(dir * 220.0);
      float h = hash31(cell);
      if (h > 0.9964) {
        float b = smoothstep(0.9964, 0.9999, h) * smoothstep(0.14, 0.50, dir.y);
        skyCol += vec3(0.80, 0.88, 0.98) * b * uStarOpacity;
      }
    }

    gl_FragColor = vec4(skyCol, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const TERRAIN_VERTEX_SHADER = /* glsl */ `
  attribute float aElevM;
  attribute float aBlockElevY;
  attribute float aAO;

  uniform float uGfsMorph;

  varying vec2 vUv;
  varying vec3 vWorldPos;
  varying vec3 vNormalW;
  varying float vElevM;
  varying float vAO;

  void main() {
    vUv = uv;
    vElevM = aElevM;
    vAO = aAO;

    // En modo GFS 27 km el relieve colapsa notablemente hacia el bloque promedio 27 km
    vec3 pos = position;
    pos.y = mix(position.y, aBlockElevY, uGfsMorph * 0.54);

    vec4 worldPos = modelMatrix * vec4(pos, 1.0);
    vWorldPos = worldPos.xyz;
    vNormalW = normalize(mat3(modelMatrix) * normal);

    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const TERRAIN_FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uTex3km;
  uniform sampler2D uTexGfs;
  uniform vec2 uHiSize;
  uniform vec2 uGridSize;
  uniform float uBlockCells;

  // Pesos de capítulos (morphing continuo 0..1)
  uniform float uGfsMorph;
  uniform float uFrostWeight;
  uniform float uFireWeight;
  uniform float uDualWeight;
  uniform float uTacticalWeight;
  uniform float uContourWeight;
  uniform float uAlpenglow;

  // Iluminación y atmósfera
  uniform vec3 uSunDir;
  uniform vec3 uSunColor;
  uniform float uSunIntensity;
  uniform vec3 uSkyAmbient;
  uniform vec3 uGroundAmbient;
  uniform vec3 uRimColor;
  uniform float uRimIntensity;
  uniform vec3 uFogColor;
  uniform float uFogDensity;
  uniform vec3 uZenithColor;
  uniform vec3 uMidSkyColor;
  uniform vec3 uHorizonColor;
  uniform vec3 uGroundColor;
  uniform float uSunGlow;

  varying vec2 vUv;
  varying vec3 vWorldPos;
  varying vec3 vNormalW;
  varying float vElevM;
  varying float vAO;

  ${SKY_SAMPLE_GLSL}

  vec3 srgbToLin(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
  }

  float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
  }

  float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
      mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
      u.y
    );
  }

  // Ridged FBM de 5 octavas para facetas graníticas, aristas y canaletas glaciares
  float alpineCragFbm(vec2 p) {
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    float sum = 0.0;
    float amp = 0.54;
    float weight = 1.0;
    vec2 q = p;
    for (int i = 0; i < 5; i++) {
      float n = vnoise(q);
      float r = 1.0 - abs(n * 2.0 - 1.0);
      r = r * r * weight;
      weight = clamp(0.24 + r * 1.6, 0.24, 1.0);
      sum += r * amp;
      q = rot * q * 2.12 + vec2(13.7, -7.9);
      amp *= 0.47;
    }
    return sum;
  }

  void main() {
    vec3 Ngeom = normalize(vNormalW);
    vec3 V = normalize(cameraPosition - vWorldPos);
    vec3 L = normalize(uSunDir);
    float dist = length(cameraPosition - vWorldPos);
    float geomSlope = clamp(1.0 - Ngeom.y, 0.0, 1.0);

    // Perturbación analítica nítida de normales (aristas cristalinas y rocas fracturadas)
    vec2 cragUV = vWorldPos.xz * 0.92;
    float eps = clamp(dist * 0.0020, 0.025, 0.14);
    float hC = alpineCragFbm(cragUV);
    float hX = alpineCragFbm(cragUV + vec2(eps, 0.0));
    float hZ = alpineCragFbm(cragUV + vec2(0.0, eps));
    float dHdx = (hX - hC) / eps;
    float dHdz = (hZ - hC) / eps;

    float highSnowSoften = smoothstep(4650.0, 5350.0, vElevM) * (1.0 - smoothstep(0.35, 0.62, geomSlope));
    float detailAmp = mix(0.20, 0.56, smoothstep(0.06, 0.42, geomSlope))
                    * (1.0 - highSnowSoften * 0.28)
                    * (1.0 - uGfsMorph * 0.92);
    vec3 Ndetail = normalize(Ngeom + vec3(-dHdx * detailAmp, 0.0, -dHdz * detailAmp));
    vec3 N = normalize(mix(Ndetail, vec3(0.0, 1.0, 0.0), uGfsMorph * 0.42));
    float detailSlope = clamp(1.0 - Ndetail.y, 0.0, 1.0);

    // Muestreo de campos físicos reales (3 km y GFS 27 km)
    vec2 uv3 = (vUv * (uHiSize - 1.0) + 0.5) / uHiSize;
    vec4 f3 = texture2D(uTex3km, uv3);
    float fire3 = f3.r;
    float frost3 = f3.g;
    float dual3 = f3.b * 2.0 - 1.0;

    vec2 cellCoord = vUv * (uGridSize - 1.0);
    vec2 blockCoord = cellCoord / uBlockCells;
    vec2 blockCenterCell = (floor(blockCoord) + 0.5) * uBlockCells;
    vec2 uvGfs = (clamp(blockCenterCell, vec2(0.0), uGridSize - 1.0) + 0.5) / uGridSize;
    vec4 fg = texture2D(uTexGfs, uvGfs);
    float gfsTemp01 = fg.a;
    float gfsDual = fg.b * 2.0 - 1.0;

    // ── 1. Albedo alpino luminoso (granito andino + morrena + nieve glaciar nítida) ──
    float fineGrain = vnoise(vWorldPos.xz * 5.2);
    float strataNoise = vnoise(vec2(vWorldPos.x * 1.1, vElevM * 0.0045));
    float rockNoise = clamp(hC * 0.66 + fineGrain * 0.22 + strataNoise * 0.12, 0.0, 1.0);
    float strata = sin(vElevM * 0.028 + hC * 4.2) * 0.5 + 0.5;

    // Paleta rocosa mineral más luminosa para evitar bandas negras bajo la nieve
    vec3 valleyPuna  = srgbToLin(vec3(0.415, 0.380, 0.315)); // #6A6150 pajonal andino seco
    vec3 warmGranite = srgbToLin(vec3(0.515, 0.460, 0.398)); // #837566 granito Cordillera Blanca
    vec3 cliffSlate  = srgbToLin(vec3(0.388, 0.395, 0.415)); // #63656A escarpe granítico luminoso
    vec3 paleScree   = srgbToLin(vec3(0.635, 0.585, 0.518)); // #A29584 morrena y canchal
    vec3 glacierSnow = srgbToLin(vec3(0.955, 0.968, 0.985)); // #F4F7FB nieve polvo fresca
    vec3 seracIce    = srgbToLin(vec3(0.665, 0.805, 0.925)); // #AACDF0 hielo glaciar turquesa-azul

    float hValley = smoothstep(1300.0, 2950.0, vElevM);
    float hHighRock = smoothstep(2950.0, 4050.0, vElevM);
    vec3 rockBase = mix(valleyPuna, warmGranite, hValley);
    rockBase = mix(rockBase, mix(cliffSlate, paleScree, strata * 0.52 + rockNoise * 0.48), hHighRock);
    // Paredes verticales conservan textura granítica azul-gris visible (CERO negro plano)
    rockBase = mix(rockBase, cliffSlate, smoothstep(0.34, 0.68, detailSlope) * 0.68);
    rockBase *= (0.90 + 0.20 * rockNoise);

    // Distribución alpina realista de nieve: aristas limpias, canaletas nevadas, glaciares > 4,200 m
    float windStreak = vnoise(vec2(vWorldPos.x * 0.62 + vWorldPos.z * 0.28, vWorldPos.z * 0.78 - vWorldPos.x * 0.22));
    float gullyBias = (0.48 - hC) * 320.0 + (windStreak - 0.5) * 260.0;
    float snowElev = vElevM + gullyBias - detailSlope * 640.0;
    float highSnow = smoothstep(4120.0, 4660.0, snowElev);
    float ledgeRetention = 1.0 - smoothstep(0.38, 0.66, detailSlope);
    float summitCap = smoothstep(4680.0, 5220.0, vElevM) * (1.0 - smoothstep(0.58, 0.82, detailSlope));
    // Canaletas / couloirs nevados bajando por grietas hasta 3,850 m
    float couloirSnow = smoothstep(3820.0, 4400.0, vElevM)
                      * smoothstep(0.36, 0.06, detailSlope)
                      * smoothstep(0.46, 0.80, 1.0 - hC) * 0.64;
    // Costillas rocosas afiladas asomando en paredes empinadas
    float rockRibBreak = smoothstep(0.52, 0.78, hC) * smoothstep(0.32, 0.58, detailSlope) * 0.42;
    float totalSnow = clamp(max(highSnow * ledgeRetention, summitCap) + couloirSnow - rockRibBreak, 0.0, 1.0);

    // Hielo azulado en seracs empinados y hoyas sombreadas; nieve pura en repisas iluminadas
    float iceMix = clamp((1.0 - vAO) * 0.85 + smoothstep(0.30, 0.62, detailSlope) * 0.42, 0.0, 0.78);
    vec3 snowCol = mix(glacierSnow, seracIce, iceMix * 0.58);
    vec3 photoAlbedo = mix(rockBase, snowCol, totalSnow);

    // ── 2. Capas científicas de los 8 capítulos ────────────────────────────
    vec3 albedo = photoAlbedo;

    // 2a. Helada nocturna 3 km (Ch 3 temprana)
    if (uFrostWeight > 0.005) {
      vec3 frostDeep = srgbToLin(vec3(0.095, 0.305, 0.540));
      vec3 frostIce  = srgbToLin(vec3(0.285, 0.620, 0.860));
      vec3 frostPale = srgbToLin(vec3(0.72, 0.88, 0.97));
      float fi = smoothstep(0.12, 0.76, frost3);
      vec3 frostRamp = mix(frostDeep, frostIce, smoothstep(0.14, 0.54, frost3));
      frostRamp = mix(frostRamp, frostPale, smoothstep(0.58, 0.92, frost3));
      vec3 coolBase = mix(photoAlbedo, photoAlbedo * vec3(0.76, 0.85, 0.96), 0.48);
      vec3 frostLayer = mix(coolBase, frostRamp, fi * 0.86);
      albedo = mix(albedo, frostLayer, uFrostWeight);
    }

    // 2b. Incendio vespertino 3 km (Ch 3 tardía)
    if (uFireWeight > 0.005) {
      vec3 ochre     = srgbToLin(vec3(0.90, 0.50, 0.19));
      vec3 vermilion = srgbToLin(vec3(0.84, 0.28, 0.16));
      vec3 deepEmber = srgbToLin(vec3(0.62, 0.13, 0.09));
      float fi = smoothstep(0.34, 0.90, fire3);
      vec3 fireRamp = mix(ochre, vermilion, smoothstep(0.44, 0.76, fire3));
      fireRamp = mix(fireRamp, deepEmber, smoothstep(0.80, 1.0, fire3));
      vec3 dryBase = mix(albedo, albedo * vec3(0.95, 0.87, 0.80), 0.36 * uFireWeight * (1.0 - uFrostWeight * 0.6));
      float fireBlend = fi * 0.88 * (1.0 - totalSnow * 0.65) * uFireWeight;
      albedo = mix(dryBase, fireRamp, fireBlend);
    }

    // 2c. Solución 3 km nítida (Ch 4 Arquitectura + Ch 5 Física)
    if (uDualWeight > 0.005) {
      vec3 ochre     = srgbToLin(vec3(0.88, 0.49, 0.18));
      vec3 vermilion = srgbToLin(vec3(0.82, 0.27, 0.16));
      vec3 frostBlue = srgbToLin(vec3(0.28, 0.60, 0.84));
      vec3 deepBlue  = srgbToLin(vec3(0.11, 0.32, 0.55));

      float fireAmt = smoothstep(0.40, 0.90, max(fire3, max(dual3, 0.0)));
      float frostAmt = smoothstep(0.24, 0.74, frost3) * (1.0 - fireAmt * 0.72);
      vec3 fireTone = mix(ochre, vermilion, smoothstep(0.52, 0.86, fire3));
      vec3 frostTone = mix(frostBlue, deepBlue, smoothstep(0.32, 0.76, frost3));

      vec3 dualLayer = mix(photoAlbedo, photoAlbedo * 0.90, 0.28);
      dualLayer = mix(dualLayer, frostTone, frostAmt * 0.78);
      dualLayer = mix(dualLayer, fireTone, fireAmt * 0.84 * (1.0 - totalSnow * 0.55));
      dualLayer = mix(dualLayer, glacierSnow, smoothstep(4800.0, 5300.0, vElevM) * totalSnow * 0.64);
      albedo = mix(albedo, dualLayer, uDualWeight);
    }

    // 2d. Modo táctico COER / Validación 00 UTC (granito sobrio + focos nítidos)
    if (uTacticalWeight > 0.005) {
      vec3 slateBase = mix(srgbToLin(vec3(0.24, 0.28, 0.34)), srgbToLin(vec3(0.44, 0.48, 0.52)), clamp(vElevM / 5600.0, 0.0, 1.0));
      slateBase = mix(slateBase, srgbToLin(vec3(0.84, 0.88, 0.94)), totalSnow * 0.74);
      vec3 vermilion = srgbToLin(vec3(0.84, 0.28, 0.16));
      vec3 ochre     = srgbToLin(vec3(0.88, 0.50, 0.19));
      float hot = smoothstep(0.60, 0.94, fire3);
      vec3 tacLayer = mix(slateBase, mix(ochre, vermilion, smoothstep(0.70, 0.95, fire3)), hot * 0.78);
      albedo = mix(albedo, tacLayer, uTacticalWeight);
    }

    // 2e. Morph GFS 27 km (bloques toscos 9×9 + malla arquitectónica 1px)
    float gfsGridMask = 0.0;
    float gfsSubGrid = 0.0;
    if (uGfsMorph > 0.005) {
      vec3 gfsCold = srgbToLin(vec3(0.22, 0.40, 0.60));
      vec3 gfsMid  = srgbToLin(vec3(0.46, 0.52, 0.56));
      vec3 gfsWarm = srgbToLin(vec3(0.76, 0.52, 0.34));
      vec3 gfsBlockCol = mix(gfsCold, gfsMid, smoothstep(0.28, 0.56, gfsTemp01));
      gfsBlockCol = mix(gfsBlockCol, gfsWarm, smoothstep(0.56, 0.84, gfsTemp01));
      gfsBlockCol = mix(gfsBlockCol, srgbToLin(vec3(0.76, 0.40, 0.24)), smoothstep(0.35, 0.95, max(gfsDual, 0.0)) * 0.24);

      vec2 gf = abs(fract(blockCoord - 0.5) - 0.5);
      vec2 fw = max(fwidth(blockCoord), vec2(0.004));
      vec2 gridXY = 1.0 - smoothstep(vec2(0.0), fw * 1.6, gf);
      gfsGridMask = max(gridXY.x, gridXY.y) * uGfsMorph;

      // Sub-retícula sutil dentro de cada macro-celda 27 km para mostrar el factor 9×9
      vec2 sf = abs(fract(cellCoord - 0.5) - 0.5);
      vec2 sfw = max(fwidth(cellCoord), vec2(0.01));
      vec2 sxy = 1.0 - smoothstep(vec2(0.0), sfw * 1.05, sf);
      gfsSubGrid = max(sxy.x, sxy.y) * uGfsMorph * 0.16;

      albedo = mix(albedo, gfsBlockCol, uGfsMorph * 0.88);
    }

    // ── 3. Iluminación fotográfica alpina luminosa (alpenglow + sombras cobalto) ──
    float ndl = dot(N, L);
    float sunDiff = clamp((ndl + 0.22) / 1.22, 0.0, 1.0);
    sunDiff = mix(sunDiff, sqrt(sunDiff), 0.26);

    // Sombras respiran con luz celeste de gran altitud (CERO caras negras aplastadas)
    float hemiT = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 ambient = mix(uGroundAmbient, uSkyAmbient, hemiT) * (0.82 + 0.22 * vAO);

    // Rebote difuso opuesto al sol para definir volumen en caras umbrías
    vec3 skyFillDir = normalize(vec3(-L.x, 0.55, -L.z));
    float backDiffuse = clamp(dot(N, skyFillDir) * 0.5 + 0.5, 0.0, 1.0);
    vec3 diffuseFill = uRimColor * backDiffuse * uRimIntensity * 0.42 * (0.76 + 0.24 * vAO);

    // Alpenglow sutil en glaciares y crestas altas mirando hacia el amanecer/atardecer
    float highGlowMask = smoothstep(4200.0, 5400.0, vElevM) * smoothstep(0.05, 0.65, ndl) * (0.45 + 0.55 * totalSnow);
    vec3 alpenglowCol = srgbToLin(vec3(1.0, 0.84, 0.62)) * highGlowMask * uAlpenglow * 0.22 * (1.0 - uGfsMorph);

    // Destello seco cristalino exclusivamente en nieve glaciar orientada al sol
    vec3 H = normalize(L + V);
    float snowGlint = pow(max(dot(N, H), 0.0), 18.0)
                    * smoothstep(0.65, 0.96, totalSnow)
                    * smoothstep(0.20, 0.60, ndl)
                    * (1.0 - uGfsMorph)
                    * 0.075;

    vec3 lit = albedo * (ambient + diffuseFill + uSunColor * sunDiff * uSunIntensity * (0.78 + 0.22 * vAO))
             + alpenglowCol
             + uSunColor * snowGlint * uSunIntensity;

    // Curvas de nivel arquitectónicas cada 500 m (Ch 5 Física, Ch 6 Validación, Ch 7 COER)
    if (uContourWeight > 0.005) {
      float c500 = abs(fract(vElevM / 500.0 + 0.5) - 0.5);
      float cLine = 1.0 - smoothstep(0.0, max(fwidth(vElevM / 500.0) * 1.2, 0.014), c500);
      float c1000 = abs(fract(vElevM / 1000.0 + 0.5) - 0.5);
      float cMajor = 1.0 - smoothstep(0.0, max(fwidth(vElevM / 1000.0) * 1.45, 0.012), c1000);
      vec3 contourCol = srgbToLin(vec3(0.89, 0.78, 0.58));
      lit = mix(lit, contourCol, clamp(cLine * 0.20 + cMajor * 0.22, 0.0, 0.45) * uContourWeight * (1.0 - uGfsMorph));
    }

    // Superposición limpia de líneas 1px de celda GFS 27 km
    if (gfsGridMask > 0.001 || gfsSubGrid > 0.001) {
      vec3 lineCol = srgbToLin(vec3(0.92, 0.95, 0.99));
      lit = mix(lit, lineCol, clamp(gfsGridMask * 0.54 + gfsSubGrid * 0.35, 0.0, 0.65));
    }

    // ── 4. Perspectiva aérea acoplada al cielo continuo (CERO costura) ──
    vec3 viewDir = normalize(vWorldPos - cameraPosition);
    vec3 skyMatch = sampleContinuousSky(
      viewDir,
      uZenithColor,
      uMidSkyColor,
      uHorizonColor,
      uGroundColor,
      uSunDir,
      uSunColor,
      uSunGlow
    );

    float heightAtten = exp(-max(vWorldPos.y - 2.4, 0.0) * 0.072);
    float fogFactor = 1.0 - exp(-pow(dist * uFogDensity * (0.60 + 0.46 * heightAtten), 1.62));
    float edgeDist = min(min(vUv.x, 1.0 - vUv.x), min(vUv.y, 1.0 - vUv.y));
    float edgeHaze = (1.0 - smoothstep(0.0, 0.048, edgeDist)) * 0.58;
    fogFactor = clamp(max(fogFactor, edgeHaze), 0.0, 0.94);

    vec3 aerialColor = mix(uFogColor, skyMatch, 0.80);
    vec3 finalCol = mix(lit, aerialColor, fogFactor);

    gl_FragColor = vec4(finalCol, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const SKIRT_VERTEX_SHADER = /* glsl */ `
  attribute float aBlockElevY;
  attribute float aIsTop;
  uniform float uGfsMorph;
  varying float vIsTop;
  varying vec3 vWorldPos;
  void main() {
    vIsTop = aIsTop;
    vec3 pos = position;
    if (aIsTop > 0.5) {
      pos.y = mix(position.y, aBlockElevY, uGfsMorph * 0.54);
    }
    vec4 wp = modelMatrix * vec4(pos, 1.0);
    vWorldPos = wp.xyz;
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const SKIRT_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uFogColor;
  uniform float uFogDensity;
  uniform vec3 uZenithColor;
  uniform vec3 uMidSkyColor;
  uniform vec3 uHorizonColor;
  uniform vec3 uGroundColor;
  uniform vec3 uSunDir;
  uniform vec3 uSunColor;
  uniform float uSunGlow;
  varying float vIsTop;
  varying vec3 vWorldPos;

  ${SKY_SAMPLE_GLSL}

  void main() {
    vec3 viewDir = normalize(vWorldPos - cameraPosition);
    vec3 skyMatch = sampleContinuousSky(
      viewDir, uZenithColor, uMidSkyColor, uHorizonColor, uGroundColor, uSunDir, uSunColor, uSunGlow
    );
    vec3 rimRock = mix(vec3(0.08, 0.11, 0.15), uFogColor, 0.58);
    float topFade = smoothstep(0.14, 1.0, clamp(vIsTop, 0.0, 1.0));
    vec3 col = mix(skyMatch, rimRock, topFade * 0.72);
    float dist = length(cameraPosition - vWorldPos);
    float fogFactor = clamp(1.0 - exp(-pow(dist * uFogDensity * 1.15, 1.55)), 0.0, 0.96);
    col = mix(col, skyMatch, fogFactor);
    gl_FragColor = vec4(col, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const BEACON_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const BEACON_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uColor;
  uniform float uOpacity;
  uniform float uTime;
  varying vec2 vUv;
  void main() {
    float fadeUp = pow(1.0 - vUv.y, 1.80);
    float pulse = 0.88 + 0.12 * sin(uTime * 1.9 - vUv.y * 5.2);
    float alpha = fadeUp * uOpacity * pulse * 0.68;
    gl_FragColor = vec4(uColor, alpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const ARC_VERTEX_SHADER = /* glsl */ `
  attribute float aT;
  varying float vT;
  void main() {
    vT = aT;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const ARC_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uBaseColor;
  uniform vec3 uHotspotColor;
  uniform float uOpacity;
  uniform float uTime;
  uniform float uPhase;
  varying float vT;
  void main() {
    vec3 col = mix(uBaseColor, uHotspotColor, smoothstep(0.14, 0.92, vT));
    float head = fract(uTime * 0.28 + uPhase);
    float dist = abs(vT - head);
    float packet = smoothstep(0.14, 0.0, min(dist, 1.0 - dist));
    vec3 finalCol = col * (0.96 + packet * 0.78);
    float endFade = smoothstep(0.0, 0.06, vT) * smoothstep(1.0, 0.94, vT);
    float alpha = (0.54 + packet * 0.42) * endFade * uOpacity;
    gl_FragColor = vec4(finalCol, alpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const CLOUD_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  varying vec3 vWorldPos;
  void main() {
    vUv = uv;
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const CLOUD_FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uCloudTex;
  uniform vec3 uMistColor;
  uniform vec3 uShadowColor;
  uniform vec3 uSunColor;
  uniform vec3 uSunDir;
  uniform float uOpacity;
  uniform float uTime;
  uniform float uScrollDrift;
  uniform vec2 uDriftDir;
  uniform float uSeed;

  varying vec2 vUv;
  varying vec3 vWorldPos;

  void main() {
    vec2 centered = (vUv - 0.5) * 2.0;
    float r = length(centered * vec2(1.04, 1.02));
    float edgeMask = 1.0 - smoothstep(0.30, 0.96, r);
    edgeMask = edgeMask * edgeMask;

    vec2 drift = uDriftDir * (uTime * 0.014 + uScrollDrift * 0.020);
    vec2 uvA = vUv * 1.18 + drift + vec2(uSeed * 0.37, uSeed * 0.19);
    vec2 uvB = vUv * 1.92 - drift * 0.65 + vec2(0.41 + uSeed * 0.23, 0.73);
    float cA = texture2D(uCloudTex, uvA).a;
    float cB = texture2D(uCloudTex, uvB).a;
    float density = smoothstep(0.16, 0.84, cA * 0.62 + cB * 0.48);

    float dist = length(cameraPosition - vWorldPos);
    float nearFade = smoothstep(3.5, 11.5, dist);
    float farFade = 1.0 - smoothstep(70.0, 128.0, dist);

    vec3 viewDir = normalize(vWorldPos - cameraPosition);
    float forwardScatter = pow(max(dot(viewDir, normalize(uSunDir)), 0.0), 3.0) * 0.38;
    vec3 col = mix(uShadowColor, uMistColor, 0.54 + 0.46 * density);
    col = mix(col, uSunColor, forwardScatter * (0.48 + 0.52 * density));

    float alpha = density * edgeMask * nearFade * farFade * uOpacity;
    if (alpha < 0.004) discard;

    gl_FragColor = vec4(col, alpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const MOTE_VERTEX_SHADER = /* glsl */ `
  attribute float aSize;
  attribute float aAlpha;
  uniform float uPixelRatio;
  varying float vAlpha;
  void main() {
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    float depth = max(-mvPos.z, 1.0);
    float distFade = smoothstep(3.0, 9.5, depth) * (1.0 - smoothstep(44.0, 78.0, depth));
    vAlpha = aAlpha * distFade;
    gl_PointSize = clamp(aSize * uPixelRatio * (96.0 / depth), 1.4, 4.6);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const MOTE_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uColor;
  uniform float uOpacity;
  varying float vAlpha;
  void main() {
    float d = length(gl_PointCoord - vec2(0.5));
    float softDisc = 1.0 - smoothstep(0.10, 0.50, d);
    float alpha = softDisc * vAlpha * uOpacity;
    if (alpha < 0.005) discard;
    gl_FragColor = vec4(uColor, alpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const EMBER_VERTEX_SHADER = /* glsl */ `
  attribute float aSize;
  attribute float aHeat;
  uniform float uPixelRatio;
  varying float vHeat;
  void main() {
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    float depth = max(-mvPos.z, 1.0);
    float distFade = smoothstep(2.5, 8.0, depth) * (1.0 - smoothstep(42.0, 74.0, depth));
    vHeat = aHeat * distFade;
    gl_PointSize = clamp(aSize * uPixelRatio * (104.0 / depth), 1.6, 5.2);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const EMBER_FRAGMENT_SHADER = /* glsl */ `
  uniform float uOpacity;
  varying float vHeat;
  void main() {
    float d = length(gl_PointCoord - vec2(0.5));
    float core = 1.0 - smoothstep(0.08, 0.48, d);
    vec3 col = mix(vec3(0.86, 0.30, 0.14), vec3(0.98, 0.72, 0.34), clamp(vHeat * 1.2, 0.0, 1.0));
    float alpha = core * clamp(vHeat, 0.0, 1.0) * uOpacity;
    if (alpha < 0.008) discard;
    gl_FragColor = vec4(col, alpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

// ── Textura procedural tileable de mar de nubes andinas ────────────────────
function createMistCanvasTexture() {
  const size = 256;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(size, size);
  const data = img.data;

  const periodicNoise = (x, y, period, seedOff) => {
    const ix = Math.floor(x);
    const iy = Math.floor(y);
    const fx = x - ix;
    const fy = y - iy;
    const ux = fx * fx * (3 - 2 * fx);
    const uy = fy * fy * (3 - 2 * fy);
    const x0 = ((ix % period) + period) % period;
    const y0 = ((iy % period) + period) % period;
    const x1 = (x0 + 1) % period;
    const y1 = (y0 + 1) % period;
    const n00 = hash2D(x0 + seedOff, y0 + seedOff * 3);
    const n10 = hash2D(x1 + seedOff, y0 + seedOff * 3);
    const n01 = hash2D(x0 + seedOff, y1 + seedOff * 3);
    const n11 = hash2D(x1 + seedOff, y1 + seedOff * 3);
    return lerp(lerp(n00, n10, ux), lerp(n01, n11, ux), uy);
  };

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const wx = periodicNoise(u * 4, v * 4, 4, 17) - 0.5;
      const wy = periodicNoise(u * 4, v * 4, 4, 53) - 0.5;
      const wu = u + wx * 0.15;
      const wv = v + wy * 0.15;

      const n1 = periodicNoise(wu * 4, wv * 4, 4, 7);
      const n2 = periodicNoise(wu * 8, wv * 8, 8, 31);
      const n3 = periodicNoise(wu * 16, wv * 16, 16, 89);
      const n4 = periodicNoise(wu * 32, wv * 32, 32, 137);
      const cloud = n1 * 0.45 + n2 * 0.29 + n3 * 0.17 + n4 * 0.09;
      const alpha = clamp01(smoothstep(0.22, 0.78, cloud));

      const idx = (y * size + x) * 4;
      data[idx] = 248;
      data[idx + 1] = 248;
      data[idx + 2] = 250;
      data[idx + 3] = Math.round(alpha * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

// ── Clase Principal Exportada ──────────────────────────────────────────────
export class CordilleraExpedition3D {
  constructor(canvasEl, labelLayerEl) {
    this.canvas = canvasEl;
    this.labelLayer = labelLayerEl;

    this.rows = GRID_ROWS;
    this.cols = GRID_COLS;
    this.hiRows = HI_ROWS;
    this.hiCols = HI_COLS;
    this.dem = null;
    this.hiDem = null;
    this.snapshot = null;

    this.targetProgress = 0;
    this.currentProgress = 0;
    this.resolutionOverride = null;
    this.panelOpen = true;
    this.freeFlight = false;
    this.activeStageIdx = 0;

    // Suavizado de morphs
    this._panelOffsetMix = 1;
    this._gfsMorph = 0;
    this._frostWeight = 0;
    this._fireWeight = 0;
    this._dualWeight = 0;
    this._tacticalWeight = 0;
    this._contourWeight = 0;
    this._coerOpacity = 0;
    this._emberOpacity = 0;
    this._windOpacity = 0.24;
    this._windGfsBlend = 0;
    this._windIntensity01 = 0.26;
    this._targetScrollVel = 0;
    this._scrollVel = 0;
    this._scrollDrift = 0;

    this._reducedMotionMq = typeof window !== 'undefined' && window.matchMedia
      ? window.matchMedia('(prefers-reduced-motion: reduce)')
      : null;
    this._reducedMotion = Boolean(this._reducedMotionMq && this._reducedMotionMq.matches);
    this._isHidden = typeof document !== 'undefined' ? document.hidden : false;
    this._disposed = false;
    this._rafId = null;
    this._lastTime = 0;
    this._elapsed = 0;

    this._keys = { w: false, a: false, s: false, d: false };

    // Vectores scratch
    this._camPos = new THREE.Vector3(-10.4, 13.8, 19.6);
    this._camTarget = new THREE.Vector3(0.2, 9.8, -6.2);
    this._desiredPos = new THREE.Vector3();
    this._desiredTarget = new THREE.Vector3();
    this._viewDir = new THREE.Vector3();
    this._rightVec = new THREE.Vector3();
    this._fwdVec = new THREE.Vector3();
    this._upVec = new THREE.Vector3(0, 1, 0);
    this._projVec = new THREE.Vector3();
    this._wasdDelta = new THREE.Vector3();

    this._atmo = {
      zenith: new THREE.Color(),
      midSky: new THREE.Color(),
      horizon: new THREE.Color(),
      ground: new THREE.Color(),
      fog: new THREE.Color(),
      fogDensity: 0.0040,
      sunDir: new THREE.Vector3(),
      sunColor: new THREE.Color(),
      sunIntensity: 1.72,
      skyAmbient: new THREE.Color(),
      groundAmbient: new THREE.Color(),
      rimColor: new THREE.Color(),
      rimIntensity: 0.56,
      mistColor: new THREE.Color(),
      mistOpacity: 0.48,
      starOpacity: 0.0,
      sunGlow: 0.88,
      alpenglow: 0.72,
      cirrusOpacity: 0.32,
    };

    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.FogExp2(0x8ba2b8, 0.0040);

    const w = (canvasEl && (canvasEl.clientWidth || window.innerWidth)) || 1280;
    const h = (canvasEl && (canvasEl.clientHeight || window.innerHeight)) || 720;
    this._width = w;
    this._height = h;

    this.camera = new THREE.PerspectiveCamera(41, w / h, 0.15, 290);
    this.camera.position.copy(this._camPos);
    this.camera.lookAt(this._camTarget);

    this.renderer = new THREE.WebGLRenderer({
      canvas: canvasEl,
      antialias: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h, false);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.10;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    this.controls = new OrbitControls(this.camera, canvasEl);
    this.controls.enabled = false;
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.enablePan = true;
    this.controls.enableZoom = true;
    this.controls.maxPolarAngle = Math.PI * 0.485;
    this.controls.minDistance = 6.0;
    this.controls.maxDistance = 80.0;
    this.controls.target.copy(this._camTarget);

    this.hemiLight = new THREE.HemisphereLight(0x8ab4de, 0x476280, 1.05);
    this.scene.add(this.hemiLight);
    this.dirLight = new THREE.DirectionalLight(0xffe8be, 1.55);
    this.dirLight.position.set(28, 20, -14);
    this.scene.add(this.dirLight);

    // Grupos de escena
    this.skyMesh = null;
    this.skyMat = null;
    this.terrainMesh = null;
    this.terrainMat = null;
    this.skirtMesh = null;
    this.skirtMat = null;
    this.tex3km = null;
    this.texGfs = null;

    this.mistGroup = new THREE.Group();
    this.mistMeshes = [];
    this.mistMats = [];
    this.mistTexture = null;
    this.scene.add(this.mistGroup);

    // Motas atmosféricas alpinas
    this.motePoints = null;
    this.moteMat = null;
    this._motePos = new Float32Array(MOTE_COUNT * 3);
    this._moteSeed = new Float32Array(MOTE_COUNT);

    // Pavesas térmicas de incendios reales (Ch 3b / Ch 5)
    this.emberPoints = null;
    this.emberMat = null;
    this._emberPos = new Float32Array(EMBER_COUNT * 3);
    this._emberHeat = new Float32Array(EMBER_COUNT);
    this._emberOrigin = [];
    this._emberLife = new Float32Array(EMBER_COUNT);

    // 540 líneas de viento con gradiente de velocidad
    this.windLines = null;
    this.windMat = null;
    this._u3km = null;
    this._v3km = null;
    this._uGfs = null;
    this._vGfs = null;
    this._windR = new Float32Array(WIND_COUNT);
    this._windC = new Float32Array(WIND_COUNT);
    this._windLife = new Float32Array(WIND_COUNT);
    this._windSpeed = new Float32Array(WIND_COUNT);
    this._windTrailR = new Float32Array(WIND_COUNT * (WIND_SEGMENTS + 1));
    this._windTrailC = new Float32Array(WIND_COUNT * (WIND_SEGMENTS + 1));

    // Red de bases y arcos COER/SERNANP (Ch 7)
    this.coerGroup = new THREE.Group();
    this.coerGroup.visible = false;
    this.beaconMats = [];
    this.arcMats = [];
    this.plinthMats = [];
    this.scene.add(this.coerGroup);

    this._labelItems = [];
    this._labelOrder = [];

    this._buildCameraSplines();
    this._buildSkyDome();
    this._buildValleyMist();
    this._buildAlpineMotes();
    this._bindEvents();
  }

  _gridToWorldX(c) {
    return (c - (this.cols - 1) * 0.5) * SCALE_X;
  }

  _gridToWorldZ(r) {
    return ((this.rows - 1) * 0.5 - r) * SCALE_Z;
  }

  _sampleHiDemElev(r, c) {
    if (!this.hiDem) return 0;
    const hr = clamp((r / (this.rows - 1)) * (this.hiRows - 1), 0, this.hiRows - 1);
    const hc = clamp((c / (this.cols - 1)) * (this.hiCols - 1), 0, this.hiCols - 1);
    const r0 = Math.floor(hr);
    const c0 = Math.floor(hc);
    const r1 = Math.min(this.hiRows - 1, r0 + 1);
    const c1 = Math.min(this.hiCols - 1, c0 + 1);
    const fr = hr - r0;
    const fc = hc - c0;
    const i00 = r0 * this.hiCols + c0;
    const i01 = r0 * this.hiCols + c1;
    const i10 = r1 * this.hiCols + c0;
    const i11 = r1 * this.hiCols + c1;
    const a = this.hiDem[i00] * (1 - fc) + this.hiDem[i01] * fc;
    const b = this.hiDem[i10] * (1 - fc) + this.hiDem[i11] * fc;
    return a * (1 - fr) + b * fr;
  }

  _sampleWorldTerrainY(x, z) {
    const c = x / SCALE_X + (this.cols - 1) * 0.5;
    const r = (this.rows - 1) * 0.5 - z / SCALE_Z;
    if (r < 0 || r > this.rows - 1 || c < 0 || c > this.cols - 1) return 0;
    return this._sampleHiDemElev(r, c) * ELEV_SCALE;
  }

  // ── Curvas cinematográficas de cámara (10 nodos para 8 capítulos técnicos) ──
  _buildCameraSplines() {
    this.posCurve = new THREE.CatmullRomCurve3(
      [
        new THREE.Vector3(-10.4, 13.8, 19.6),   // p=0.00 Ch1 Hero Alpino panorámico
        new THREE.Vector3(-22.0, 21.8, 14.2),   // p=0.14 Ascenso sinóptico
        new THREE.Vector3(-24.2, 24.4, 8.6),    // p=0.22 Ch2 Problemática GFS 27 km (bloques)
        new THREE.Vector3(-17.4, 17.8, 16.4),   // p=0.33 Ch3 Impacto Dual (helada -> incendio + pavesas)
        new THREE.Vector3(-21.2, 17.4, 6.2),    // p=0.45 Ch4 Arquitectura IA FiLM (Huascarán + switch 3km/27km)
        new THREE.Vector3(-13.8, 15.2, 0.8),    // p=0.58 Ch5 Física Acoplada 3 km (quebrada Llanganuco + vientos)
        new THREE.Vector3(-22.4, 21.2, -7.8),   // p=0.71 Ch6 Validación & 00 UTC (vista científica alta)
        new THREE.Vector3(-11.4, 13.8, 17.8),   // p=0.83 Ch7 Despacho COER (Huaraz + balizas + arcos)
        new THREE.Vector3(-18.6, 18.8, -5.8),   // p=0.92 Ascenso junto a la pared oeste del Huascarán
        new THREE.Vector3(-12.2, 18.4, -22.6),  // p=1.00 Ch8 Amanecer sobre Alpamayo y Huascarán
      ],
      false,
      'centripetal',
      0.5
    );

    this.targetCurve = new THREE.CatmullRomCurve3(
      [
        new THREE.Vector3(0.2, 9.8, -6.2),      // Cumbre Huascarán y cresta blanca
        new THREE.Vector3(0.3, 6.8, -2.2),      // Cordillera Blanca central
        new THREE.Vector3(0.8, 6.0, -1.2),      // Macro-bloques GFS 27 km
        new THREE.Vector3(1.8, 6.8, 3.2),       // Quebradas y Callejón de Huaylas
        new THREE.Vector3(-0.3, 7.6, -4.0),     // Eje Llanganuco-Huascarán
        new THREE.Vector3(0.6, 7.8, -5.8),      // Llanganuco y crestas ventosas
        new THREE.Vector3(0.2, 6.8, -1.6),      // Dominio completo 70×35
        new THREE.Vector3(2.4, 7.0, 5.2),       // Huaraz · COER y Quilcayhuanca
        new THREE.Vector3(-0.8, 8.8, -6.0),     // Glaciar Huascarán
        new THREE.Vector3(-0.7, 9.0, -6.5),     // Amanecer Alpamayo-Huascarán
      ],
      false,
      'centripetal',
      0.5
    );
  }

  _buildSkyDome() {
    const geo = new THREE.SphereGeometry(205, 36, 26);
    this.skyMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      fog: false,
      uniforms: {
        uZenithColor: { value: new THREE.Color('#061A3B') },
        uMidSkyColor: { value: new THREE.Color('#27558A') },
        uHorizonColor: { value: new THREE.Color('#E3CCA2') },
        uGroundColor: { value: new THREE.Color('#395370') },
        uSunDir: { value: new THREE.Vector3(0.84, 0.27, -0.34).normalize() },
        uSunColor: { value: new THREE.Color('#FFE8BE') },
        uSunGlow: { value: 0.88 },
        uStarOpacity: { value: 0.0 },
        uCirrusOpacity: { value: 0.32 },
        uTime: { value: 0 },
      },
      vertexShader: SKY_VERTEX_SHADER,
      fragmentShader: SKY_FRAGMENT_SHADER,
    });
    this.skyMesh = new THREE.Mesh(geo, this.skyMat);
    this.skyMesh.frustumCulled = false;
    this.skyMesh.renderOrder = -10;
    this.scene.add(this.skyMesh);
  }

  _buildValleyMist() {
    this.mistTexture = createMistCanvasTexture();
    const layers = [
      { w: 38, h: 58, x: -6.4, y: 3.75, z: 3.8, rotY: -0.14, dx: 0.78, dz: -0.45, opMul: 1.00, seed: 1.1 },
      { w: 34, h: 52, x: -4.8, y: 4.52, z: -1.8, rotY: 0.10, dx: -0.62, dz: 0.52, opMul: 0.92, seed: 2.7 },
      { w: 30, h: 44, x: -7.6, y: 5.18, z: 10.6, rotY: -0.22, dx: 0.58, dz: -0.38, opMul: 0.84, seed: 4.3 },
      { w: 28, h: 40, x: -4.4, y: 5.82, z: -9.8, rotY: 0.16, dx: -0.48, dz: -0.54, opMul: 0.70, seed: 6.1 },
      { w: 25, h: 35, x: -1.8, y: 6.38, z: 4.6, rotY: -0.08, dx: 0.44, dz: 0.36, opMul: 0.56, seed: 8.5 },
    ];

    for (let i = 0; i < layers.length; i++) {
      const cfg = layers[i];
      const geo = new THREE.PlaneGeometry(cfg.w, cfg.h, 1, 1);
      geo.rotateX(-Math.PI * 0.5);
      const mat = new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide,
        uniforms: {
          uCloudTex: { value: this.mistTexture },
          uMistColor: { value: new THREE.Color('#F2ECE0') },
          uShadowColor: { value: new THREE.Color('#5A7594') },
          uSunColor: { value: new THREE.Color('#FFE8BE') },
          uSunDir: { value: new THREE.Vector3(0.84, 0.27, -0.34).normalize() },
          uOpacity: { value: 0.48 * cfg.opMul },
          uTime: { value: 0 },
          uScrollDrift: { value: 0 },
          uDriftDir: { value: new THREE.Vector2(cfg.dx, cfg.dz) },
          uSeed: { value: cfg.seed },
        },
        vertexShader: CLOUD_VERTEX_SHADER,
        fragmentShader: CLOUD_FRAGMENT_SHADER,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(cfg.x, cfg.y, cfg.z);
      mesh.rotation.y = cfg.rotY;
      mesh.renderOrder = 2;
      mesh.userData = { baseX: cfg.x, baseZ: cfg.z, opMul: cfg.opMul };
      this.mistGroup.add(mesh);
      this.mistMeshes.push(mesh);
      this.mistMats.push(mat);
    }
  }

  _buildAlpineMotes() {
    const sizes = new Float32Array(MOTE_COUNT);
    const alphas = new Float32Array(MOTE_COUNT);
    for (let i = 0; i < MOTE_COUNT; i++) {
      this._motePos[i * 3] = lerp(-18.5, 16.0, hash2D(i, 101));
      this._motePos[i * 3 + 1] = lerp(5.6, 16.8, hash2D(i, 211));
      this._motePos[i * 3 + 2] = lerp(-26.5, 23.5, hash2D(i, 307));
      sizes[i] = lerp(1.05, 2.4, hash2D(i, 409));
      alphas[i] = lerp(0.34, 0.88, hash2D(i, 503));
      this._moteSeed[i] = hash2D(i, 613) * Math.PI * 2;
    }

    const geo = new THREE.BufferGeometry();
    const posAttr = new THREE.BufferAttribute(this._motePos, 3);
    posAttr.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('position', posAttr);
    geo.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));
    geo.setAttribute('aAlpha', new THREE.BufferAttribute(alphas, 1));

    this.moteMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: {
        uColor: { value: new THREE.Color('#F5F2EB') },
        uOpacity: { value: 0.46 },
        uPixelRatio: { value: Math.min(window.devicePixelRatio || 1, 2) },
      },
      vertexShader: MOTE_VERTEX_SHADER,
      fragmentShader: MOTE_FRAGMENT_SHADER,
    });

    this.motePoints = new THREE.Points(geo, this.moteMat);
    this.motePoints.frustumCulled = false;
    this.motePoints.renderOrder = 3;
    this.scene.add(this.motePoints);
  }

  _buildFireEmbers(snapshot) {
    this._disposeMesh(this.emberPoints);
    const fireField = snapshot?.fire_peak?.fire_3km;
    if (!fireField) return;

    const hotCells = [];
    for (let r = 2; r < this.rows - 2; r++) {
      for (let c = 2; c < this.cols - 2; c++) {
        const val = fireField[r][c];
        if (val >= 58) hotCells.push({ r, c, val });
      }
    }
    if (!hotCells.length) return;

    const sizes = new Float32Array(EMBER_COUNT);
    this._emberOrigin = [];
    for (let i = 0; i < EMBER_COUNT; i++) {
      const pick = hotCells[Math.floor(hash2D(i, 719) * hotCells.length)];
      const r = pick.r + (hash2D(i, 811) - 0.5) * 1.4;
      const c = pick.c + (hash2D(i, 907) - 0.5) * 1.4;
      const baseElev = this._sampleHiDemElev(r, c) * ELEV_SCALE;
      const life = hash2D(i, 991);
      this._emberOrigin.push({ r, c, baseElev });
      this._emberLife[i] = life;
      sizes[i] = lerp(1.5, 3.0, hash2D(i, 1021));
      this._emberPos[i * 3] = this._gridToWorldX(c);
      this._emberPos[i * 3 + 1] = baseElev + 0.15 + life * 2.8;
      this._emberPos[i * 3 + 2] = this._gridToWorldZ(r);
      this._emberHeat[i] = Math.sin(life * Math.PI);
    }

    const geo = new THREE.BufferGeometry();
    const posAttr = new THREE.BufferAttribute(this._emberPos, 3);
    posAttr.setUsage(THREE.DynamicDrawUsage);
    const heatAttr = new THREE.BufferAttribute(this._emberHeat, 1);
    heatAttr.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('position', posAttr);
    geo.setAttribute('aHeat', heatAttr);
    geo.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));

    this.emberMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: {
        uOpacity: { value: 0 },
        uPixelRatio: { value: Math.min(window.devicePixelRatio || 1, 2) },
      },
      vertexShader: EMBER_VERTEX_SHADER,
      fragmentShader: EMBER_FRAGMENT_SHADER,
    });

    this.emberPoints = new THREE.Points(geo, this.emberMat);
    this.emberPoints.frustumCulled = false;
    this.emberPoints.renderOrder = 4;
    this.emberPoints.visible = false;
    this.scene.add(this.emberPoints);
  }

  _stepEmbers(dt) {
    if (!this.emberPoints || !this._emberOrigin.length) return;
    const show = this._emberOpacity > 0.015;
    this.emberPoints.visible = show;
    if (!show) return;

    this.emberMat.uniforms.uOpacity.value = this._emberOpacity;
    if (this._reducedMotion) return;

    const posAttr = this.emberPoints.geometry.attributes.position;
    const heatAttr = this.emberPoints.geometry.attributes.aHeat;
    const stepDt = Math.min(dt, 0.05);
    const u3 = this._u3km;
    const v3 = this._v3km;

    for (let i = 0; i < EMBER_COUNT; i++) {
      let life = this._emberLife[i] + stepDt * (0.28 + (i % 7) * 0.03);
      if (life >= 1.0) life -= 1.0;
      this._emberLife[i] = life;

      const orig = this._emberOrigin[i];
      const u = u3 ? sampleBilinear2D(u3, this.rows, this.cols, orig.r, orig.c) : 2.0;
      const v = v3 ? sampleBilinear2D(v3, this.rows, this.cols, orig.r, orig.c) : 1.0;
      const sway = Math.sin(this._elapsed * 2.2 + i * 1.3) * 0.14;

      this._emberPos[i * 3] = this._gridToWorldX(orig.c) + u * life * 0.24 + sway;
      this._emberPos[i * 3 + 1] = orig.baseElev + 0.12 + life * 3.1;
      this._emberPos[i * 3 + 2] = this._gridToWorldZ(orig.r) - v * life * 0.24;
      this._emberHeat[i] = Math.sin(life * Math.PI);
    }
    posAttr.needsUpdate = true;
    heatAttr.needsUpdate = true;
  }

  _stepMotes(dt) {
    if (!this.motePoints || this._reducedMotion) return;
    const posAttr = this.motePoints.geometry.attributes.position;
    const arr = this._motePos;
    const seeds = this._moteSeed;
    const stepDt = Math.min(dt, 0.05);
    const vel = this._scrollVel;
    const boost = 1.0 + Math.min(Math.abs(vel) * 0.14, 4.2);
    const scrollPushZ = clamp(vel * 0.085, -3.6, 3.6);
    const windMul = 0.45 + this._windIntensity01 * 0.85;
    const t = this._elapsed;

    for (let i = 0; i < MOTE_COUNT; i++) {
      const idx = i * 3;
      const seed = seeds[i];
      let x = arr[idx] + (0.34 * windMul * boost + Math.sin(t * 0.45 + seed) * 0.12) * stepDt;
      let y = arr[idx + 1] + (-0.09 + Math.cos(t * 0.62 + seed * 1.3) * 0.11) * stepDt;
      let z = arr[idx + 2] + (-0.24 * windMul * boost + scrollPushZ) * stepDt;

      if (x > 16.5) x -= 35.0;
      else if (x < -18.5) x += 35.0;
      if (y < 5.4) y = 16.8;
      else if (y > 17.0) y = 5.6;
      if (z > 24.0) z -= 50.5;
      else if (z < -26.5) z += 50.5;

      arr[idx] = x;
      arr[idx + 1] = y;
      arr[idx + 2] = z;
    }
    posAttr.needsUpdate = true;
  }

  init(snapshot) {
    if (this._disposed || !snapshot || !snapshot.grid || !snapshot.grid.dem) return;
    this.snapshot = snapshot;
    this.dem = snapshot.grid.dem;
    this.rows = snapshot.grid.rows || this.dem.length;
    this.cols = snapshot.grid.cols || this.dem[0].length;

    const fp = snapshot.fire_peak || {};
    this._u3km = fp.u_3km || null;
    this._v3km = fp.v_3km || null;
    this._uGfs = fp.u_gfs || fp.u_3km || null;
    this._vGfs = fp.v_gfs || fp.v_3km || null;

    this._buildHighResTerrain(snapshot);
    this._buildWindStreamlines();
    this._buildFireEmbers(snapshot);
    this._buildCoerNetwork(snapshot);
    this._buildLabels(snapshot.landmarks || []);

    this._applyAtmoAndMorph(this.currentProgress, 1.0);
    this._evaluateCameraSpline(this.currentProgress, this._camPos, this._camTarget);
    this.camera.position.copy(this._camPos);
    this.camera.lookAt(this._camTarget);
    this.controls.target.copy(this._camTarget);
    this.skyMesh.position.copy(this.camera.position);
    this._updateLabels();
    this.renderer.render(this.scene, this.camera);

    this._startLoop();
  }

  // ── Terreno bicúbico 240×120 + aristas alpinas esculpidas + AO + Zócalo ──
  _buildHighResTerrain(snapshot) {
    this._disposeMesh(this.terrainMesh);
    this._disposeMesh(this.skirtMesh);
    if (this.tex3km) this.tex3km.dispose();
    if (this.texGfs) this.texGfs.dispose();

    const rows = this.rows;
    const cols = this.cols;
    const hiRows = this.hiRows;
    const hiCols = this.hiCols;
    const dem = this.dem;
    const demMin = snapshot.grid.dem_min != null ? snapshot.grid.dem_min : 115;
    const demMax = snapshot.grid.dem_max != null ? snapshot.grid.dem_max : 5782;

    // 1. Macro-bloques GFS 27 km (9×9 celdas)
    const bRows = Math.ceil(rows / GFS_BLOCK_CELLS);
    const bCols = Math.ceil(cols / GFS_BLOCK_CELLS);
    const blockDemSum = new Float64Array(bRows * bCols);
    const blockFireSum = new Float64Array(bRows * bCols);
    const blockFrostSum = new Float64Array(bRows * bCols);
    const blockDualSum = new Float64Array(bRows * bCols);
    const blockTempSum = new Float64Array(bRows * bCols);
    const blockCount = new Uint16Array(bRows * bCols);

    const fp = snapshot.fire_peak || {};
    const cp = snapshot.frost_peak || {};
    const fireGfs = fp.fire_gfs;
    const dualGfs = fp.dual_gfs;
    const tGfs = fp.t_gfs;
    const frostGfs = cp.frost_gfs;

    for (let r = 0; r < rows; r++) {
      const br = Math.floor(r / GFS_BLOCK_CELLS);
      for (let c = 0; c < cols; c++) {
        const bc = Math.floor(c / GFS_BLOCK_CELLS);
        const bi = br * bCols + bc;
        blockDemSum[bi] += dem[r][c];
        blockFireSum[bi] += fireGfs ? fireGfs[r][c] : 0;
        blockFrostSum[bi] += frostGfs ? frostGfs[r][c] : 0;
        blockDualSum[bi] += dualGfs ? dualGfs[r][c] : 0;
        blockTempSum[bi] += tGfs ? tGfs[r][c] : 12;
        blockCount[bi] += 1;
      }
    }

    const blockDemMean = new Float32Array(bRows * bCols);
    for (let i = 0; i < bRows * bCols; i++) {
      blockDemMean[i] = blockDemSum[i] / Math.max(1, blockCount[i]);
    }

    const gfsData = new Uint8Array(rows * cols * 4);
    for (let r = 0; r < rows; r++) {
      const br = Math.floor(r / GFS_BLOCK_CELLS);
      for (let c = 0; c < cols; c++) {
        const bc = Math.floor(c / GFS_BLOCK_CELLS);
        const bi = br * bCols + bc;
        const cnt = Math.max(1, blockCount[bi]);
        const idx = (r * cols + c) * 4;
        gfsData[idx] = Math.round(clamp01((blockFireSum[bi] / cnt) / 100) * 255);
        gfsData[idx + 1] = Math.round(clamp01((blockFrostSum[bi] / cnt) / 100) * 255);
        gfsData[idx + 2] = Math.round(clamp01(((blockDualSum[bi] / cnt) + 100) / 200) * 255);
        gfsData[idx + 3] = Math.round(clamp01(((blockTempSum[bi] / cnt) + 8) / 36) * 255);
      }
    }
    this.texGfs = new THREE.DataTexture(gfsData, cols, rows, THREE.RGBAFormat, THREE.UnsignedByteType);
    this.texGfs.minFilter = THREE.NearestFilter;
    this.texGfs.magFilter = THREE.NearestFilter;
    this.texGfs.wrapS = THREE.ClampToEdgeWrapping;
    this.texGfs.wrapT = THREE.ClampToEdgeWrapping;
    this.texGfs.needsUpdate = true;

    // 2. Remuestreo bicúbico 70×35 -> 240×120
    const totalVerts = hiRows * hiCols;
    const baseDem = new Float32Array(totalVerts);
    const finalDem = new Float32Array(totalVerts);
    const data3km = new Uint8Array(totalVerts * 4);

    const fire3 = fp.fire_3km;
    const dual3 = fp.dual_3km;
    const frost3 = cp.frost_3km;
    const dualFrost3 = cp.dual_3km;

    for (let hr = 0; hr < hiRows; hr++) {
      const r = (hr / (hiRows - 1)) * (rows - 1);
      for (let hc = 0; hc < hiCols; hc++) {
        const c = (hc / (hiCols - 1)) * (cols - 1);
        const vi = hr * hiCols + hc;

        const elev = clamp(sampleBicubic(dem, rows, cols, r, c), Math.max(0, demMin - 30), demMax + 85);
        baseDem[vi] = elev;

        const fi = fire3 ? clamp(sampleBilinear2D(fire3, rows, cols, r, c), 0, 100) : 0;
        const fr = frost3 ? clamp(sampleBilinear2D(frost3, rows, cols, r, c), 0, 100) : 0;
        const du = dual3 ? clamp(sampleBilinear2D(dual3, rows, cols, r, c), -100, 100) : 0;
        const dc = dualFrost3 ? clamp(sampleBilinear2D(dualFrost3, rows, cols, r, c), -100, 100) : 0;

        const ti = vi * 4;
        data3km[ti] = Math.round((fi / 100) * 255);
        data3km[ti + 1] = Math.round((fr / 100) * 255);
        data3km[ti + 2] = Math.round(((du + 100) / 200) * 255);
        data3km[ti + 3] = Math.round(((dc + 100) / 200) * 255);
      }
    }

    this.tex3km = new THREE.DataTexture(data3km, hiCols, hiRows, THREE.RGBAFormat, THREE.UnsignedByteType);
    this.tex3km.minFilter = THREE.LinearFilter;
    this.tex3km.magFilter = THREE.LinearFilter;
    this.tex3km.wrapS = THREE.ClampToEdgeWrapping;
    this.tex3km.wrapT = THREE.ClampToEdgeWrapping;
    this.tex3km.needsUpdate = true;

    // 3. Esculpido Alpino de 2 niveles: aristas piramidales en cumbres + quebradas nítidas
    // Elimina la silueta redondeada del DEM 3 km conservando fielmente valles y cumbres reales
    const stepMetersR = ((rows - 1) / (hiRows - 1)) * 3000.0;
    const stepMetersC = ((cols - 1) / (hiCols - 1)) * 3000.0;

    for (let hr = 0; hr < hiRows; hr++) {
      const rUp = Math.min(hiRows - 1, hr + 1);
      const rDn = Math.max(0, hr - 1);
      const rCont = (hr / (hiRows - 1)) * (rows - 1);
      const edgeFadeR = smoothstep(0, 4, Math.min(hr, hiRows - 1 - hr));
      for (let hc = 0; hc < hiCols; hc++) {
        const cRt = Math.min(hiCols - 1, hc + 1);
        const cLt = Math.max(0, hc - 1);
        const cCont = (hc / (hiCols - 1)) * (cols - 1);
        const edgeFadeC = smoothstep(0, 4, Math.min(hc, hiCols - 1 - hc));

        const vi = hr * hiCols + hc;
        const elev = baseDem[vi];
        const dhdr = (baseDem[rUp * hiCols + hc] - baseDem[rDn * hiCols + hc]) / (Math.max(1, rUp - rDn) * stepMetersR);
        const dhdc = (baseDem[hr * hiCols + cRt] - baseDem[hr * hiCols + cLt]) / (Math.max(1, cRt - cLt) * stepMetersC);
        const slope = Math.hypot(dhdr, dhdc);

        const highPeakMask = smoothstep(3000.0, 4850.0, elev);
        const steepMask = smoothstep(0.06, 0.34, slope);
        const ridgePrimary = ridgedAreteFbm(cCont * 0.44, rCont * 0.44, 5);
        const ridgeFine = ridgedAreteFbm(cCont * 1.08 + 7.3, rCont * 1.08 - 5.1, 3);

        // Aristas agudas hasta +140 m en crestas glaciares + incisiones de quebrada en laderas
        const carveM = (
          ridgePrimary * (128.0 * highPeakMask + 52.0 * steepMask) +
          ridgeFine * (36.0 * highPeakMask + 22.0 * steepMask)
        ) * edgeFadeR * edgeFadeC;

        finalDem[vi] = Math.max(0, elev + carveM);
      }
    }
    this.hiDem = finalDem;

    // 4. AO de quebradas + buffers de geometría
    const positions = new Float32Array(totalVerts * 3);
    const uvs = new Float32Array(totalVerts * 2);
    const elevAttr = new Float32Array(totalVerts);
    const blockElevYAttr = new Float32Array(totalVerts);
    const aoAttr = new Float32Array(totalVerts);

    for (let hr = 0; hr < hiRows; hr++) {
      const rCont = (hr / (hiRows - 1)) * (rows - 1);
      const br = Math.min(bRows - 1, Math.floor(rCont / GFS_BLOCK_CELLS));
      const z = this._gridToWorldZ(rCont);
      const vCoord = hr / (hiRows - 1);

      for (let hc = 0; hc < hiCols; hc++) {
        const cCont = (hc / (hiCols - 1)) * (cols - 1);
        const bc = Math.min(bCols - 1, Math.floor(cCont / GFS_BLOCK_CELLS));
        const x = this._gridToWorldX(cCont);
        const uCoord = hc / (hiCols - 1);

        const vi = hr * hiCols + hc;
        const elevM = finalDem[vi];

        positions[vi * 3] = x;
        positions[vi * 3 + 1] = elevM * ELEV_SCALE;
        positions[vi * 3 + 2] = z;
        uvs[vi * 2] = uCoord;
        uvs[vi * 2 + 1] = vCoord;
        elevAttr[vi] = elevM;
        blockElevYAttr[vi] = blockDemMean[br * bCols + bc] * ELEV_SCALE;

        let ringSum = 0;
        const rad = 5;
        ringSum += finalDem[Math.max(0, hr - rad) * hiCols + hc];
        ringSum += finalDem[Math.min(hiRows - 1, hr + rad) * hiCols + hc];
        ringSum += finalDem[hr * hiCols + Math.max(0, hc - rad)];
        ringSum += finalDem[hr * hiCols + Math.min(hiCols - 1, hc + rad)];
        ringSum += finalDem[Math.max(0, hr - rad) * hiCols + Math.max(0, hc - rad)];
        ringSum += finalDem[Math.max(0, hr - rad) * hiCols + Math.min(hiCols - 1, hc + rad)];
        ringSum += finalDem[Math.min(hiRows - 1, hr + rad) * hiCols + Math.max(0, hc - rad)];
        ringSum += finalDem[Math.min(hiRows - 1, hr + rad) * hiCols + Math.min(hiCols - 1, hc + rad)];
        const localMean = ringSum * 0.125;
        const rel = (elevM - localMean) / 560.0;
        aoAttr[vi] = clamp(0.94 + rel * 0.28, 0.70, 1.10);
      }
    }

    const indices = new Uint32Array((hiRows - 1) * (hiCols - 1) * 6);
    let ptr = 0;
    for (let hr = 0; hr < hiRows - 1; hr++) {
      for (let hc = 0; hc < hiCols - 1; hc++) {
        const a = hr * hiCols + hc;
        const b = a + 1;
        const d = (hr + 1) * hiCols + hc;
        const e = d + 1;
        indices[ptr++] = a;
        indices[ptr++] = b;
        indices[ptr++] = d;
        indices[ptr++] = b;
        indices[ptr++] = e;
        indices[ptr++] = d;
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    geo.setAttribute('aElevM', new THREE.BufferAttribute(elevAttr, 1));
    geo.setAttribute('aBlockElevY', new THREE.BufferAttribute(blockElevYAttr, 1));
    geo.setAttribute('aAO', new THREE.BufferAttribute(aoAttr, 1));
    geo.setIndex(new THREE.BufferAttribute(indices, 1));
    geo.computeVertexNormals();

    this.terrainMat = new THREE.ShaderMaterial({
      uniforms: {
        uTex3km: { value: this.tex3km },
        uTexGfs: { value: this.texGfs },
        uHiSize: { value: new THREE.Vector2(hiCols, hiRows) },
        uGridSize: { value: new THREE.Vector2(cols, rows) },
        uBlockCells: { value: GFS_BLOCK_CELLS },
        uGfsMorph: { value: 0 },
        uFrostWeight: { value: 0 },
        uFireWeight: { value: 0 },
        uDualWeight: { value: 0 },
        uTacticalWeight: { value: 0 },
        uContourWeight: { value: 0 },
        uAlpenglow: { value: 0.72 },
        uSunDir: { value: new THREE.Vector3(0.84, 0.27, -0.34).normalize() },
        uSunColor: { value: new THREE.Color('#FFE8BE') },
        uSunIntensity: { value: 1.72 },
        uSkyAmbient: { value: new THREE.Color('#8AB4DE') },
        uGroundAmbient: { value: new THREE.Color('#476280') },
        uRimColor: { value: new THREE.Color('#A8CCF0') },
        uRimIntensity: { value: 0.56 },
        uFogColor: { value: new THREE.Color('#8BA2B8') },
        uFogDensity: { value: 0.0040 },
        uZenithColor: { value: new THREE.Color('#061A3B') },
        uMidSkyColor: { value: new THREE.Color('#27558A') },
        uHorizonColor: { value: new THREE.Color('#E3CCA2') },
        uGroundColor: { value: new THREE.Color('#395370') },
        uSunGlow: { value: 0.88 },
      },
      vertexShader: TERRAIN_VERTEX_SHADER,
      fragmentShader: TERRAIN_FRAGMENT_SHADER,
      side: THREE.FrontSide,
    });

    this.terrainMesh = new THREE.Mesh(geo, this.terrainMat);
    this.scene.add(this.terrainMesh);

    this._buildTerrainSkirt(positions, blockElevYAttr);
  }

  _buildTerrainSkirt(terrainPos, blockElevYAttr) {
    const hiRows = this.hiRows;
    const hiCols = this.hiCols;
    const verts = [];
    const blockY = [];
    const isTop = [];

    const pushEdgeQuad = (i1, i2) => {
      const x1 = terrainPos[i1 * 3], y1 = terrainPos[i1 * 3 + 1], z1 = terrainPos[i1 * 3 + 2], b1 = blockElevYAttr[i1];
      const x2 = terrainPos[i2 * 3], y2 = terrainPos[i2 * 3 + 1], z2 = terrainPos[i2 * 3 + 2], b2 = blockElevYAttr[i2];
      verts.push(x1, y1, z1, x1, SKIRT_BASE_Y, z1, x2, y2, z2);
      blockY.push(b1, SKIRT_BASE_Y, b2);
      isTop.push(1, 0, 1);
      verts.push(x2, y2, z2, x1, SKIRT_BASE_Y, z1, x2, SKIRT_BASE_Y, z2);
      blockY.push(b2, SKIRT_BASE_Y, SKIRT_BASE_Y);
      isTop.push(1, 0, 0);
    };

    for (let hc = 0; hc < hiCols - 1; hc++) {
      pushEdgeQuad(hc, hc + 1);
      const nOff = (hiRows - 1) * hiCols;
      pushEdgeQuad(nOff + hc + 1, nOff + hc);
    }
    for (let hr = 0; hr < hiRows - 1; hr++) {
      pushEdgeQuad((hr + 1) * hiCols, hr * hiCols);
      pushEdgeQuad(hr * hiCols + (hiCols - 1), (hr + 1) * hiCols + (hiCols - 1));
    }

    const xMin = this._gridToWorldX(0);
    const xMax = this._gridToWorldX(this.cols - 1);
    const zSouth = this._gridToWorldZ(0);
    const zNorth = this._gridToWorldZ(this.rows - 1);
    verts.push(
      xMin, SKIRT_BASE_Y, zSouth, xMax, SKIRT_BASE_Y, zNorth, xMax, SKIRT_BASE_Y, zSouth,
      xMin, SKIRT_BASE_Y, zSouth, xMin, SKIRT_BASE_Y, zNorth, xMax, SKIRT_BASE_Y, zNorth
    );
    for (let k = 0; k < 6; k++) {
      blockY.push(SKIRT_BASE_Y);
      isTop.push(0);
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
    geo.setAttribute('aBlockElevY', new THREE.Float32BufferAttribute(blockY, 1));
    geo.setAttribute('aIsTop', new THREE.Float32BufferAttribute(isTop, 1));

    this.skirtMat = new THREE.ShaderMaterial({
      uniforms: {
        uGfsMorph: { value: 0 },
        uFogColor: { value: new THREE.Color('#8BA2B8') },
        uFogDensity: { value: 0.0040 },
        uZenithColor: { value: new THREE.Color('#061A3B') },
        uMidSkyColor: { value: new THREE.Color('#27558A') },
        uHorizonColor: { value: new THREE.Color('#E3CCA2') },
        uGroundColor: { value: new THREE.Color('#395370') },
        uSunDir: { value: new THREE.Vector3(0.84, 0.27, -0.34).normalize() },
        uSunColor: { value: new THREE.Color('#FFE8BE') },
        uSunGlow: { value: 0.88 },
      },
      vertexShader: SKIRT_VERTEX_SHADER,
      fragmentShader: SKIRT_FRAGMENT_SHADER,
      side: THREE.DoubleSide,
    });
    this.skirtMesh = new THREE.Mesh(geo, this.skirtMat);
    this.scene.add(this.skirtMesh);
  }

  // ── 540 líneas de viento con gradiente aerodinámico de velocidad ─────────
  _buildWindStreamlines() {
    this._disposeMesh(this.windLines);

    const ptsPerLine = WIND_SEGMENTS + 1;
    for (let i = 0; i < WIND_COUNT; i++) {
      const r = hash2D(i, 11) * (this.rows - 1);
      const c = hash2D(i, 29) * (this.cols - 1);
      this._windR[i] = r;
      this._windC[i] = c;
      this._windLife[i] = 20 + hash2D(i, 47) * 65;
      this._windSpeed[i] = 4.0;
      const base = i * ptsPerLine;
      for (let s = 0; s < ptsPerLine; s++) {
        this._windTrailR[base + s] = r;
        this._windTrailC[base + s] = c;
      }
    }

    const totalVerts = WIND_COUNT * WIND_SEGMENTS * 2;
    const pos = new Float32Array(totalVerts * 3);
    const col = new Float32Array(totalVerts * 3);

    const geo = new THREE.BufferGeometry();
    const posAttr = new THREE.BufferAttribute(pos, 3);
    posAttr.setUsage(THREE.DynamicDrawUsage);
    const colAttr = new THREE.BufferAttribute(col, 3);
    colAttr.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('position', posAttr);
    geo.setAttribute('color', colAttr);

    this.windMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.24,
      depthWrite: false,
      fog: true,
    });

    this.windLines = new THREE.LineSegments(geo, this.windMat);
    this.windLines.frustumCulled = false;
    this.windLines.renderOrder = 3;
    this.scene.add(this.windLines);

    for (let k = 0; k < 8; k++) {
      this._stepWind(0.032);
    }
  }

  _stepWind(dt) {
    if (!this.windLines || !this._u3km || !this._v3km || !this.hiDem) return;
    if (this._windOpacity < 0.015) {
      this.windLines.visible = false;
      return;
    }
    this.windLines.visible = true;

    const posAttr = this.windLines.geometry.attributes.position;
    const colAttr = this.windLines.geometry.attributes.color;
    const posArr = posAttr.array;
    const colArr = colAttr.array;
    const ptsPerLine = WIND_SEGMENTS + 1;
    const rows = this.rows;
    const cols = this.cols;
    const gfsBlend = this._windGfsBlend;
    const u3 = this._u3km;
    const v3 = this._v3km;
    const ug = this._uGfs;
    const vg = this._vGfs;

    const stepScale = (this._reducedMotion ? 0.12 : 1.0) * Math.min(dt, 0.05) * 2.25;

    for (let i = 0; i < WIND_COUNT; i++) {
      let r = this._windR[i];
      let c = this._windC[i];
      const base = i * ptsPerLine;

      const u = lerp(sampleBilinear2D(u3, rows, cols, r, c), sampleBilinear2D(ug, rows, cols, r, c), gfsBlend);
      const v = lerp(sampleBilinear2D(v3, rows, cols, r, c), sampleBilinear2D(vg, rows, cols, r, c), gfsBlend);
      const speed = Math.hypot(u, v);
      this._windSpeed[i] = speed;

      for (let s = ptsPerLine - 1; s > 0; s--) {
        this._windTrailR[base + s] = this._windTrailR[base + s - 1];
        this._windTrailC[base + s] = this._windTrailC[base + s - 1];
      }

      const adv = stepScale * (0.42 + 0.092 * speed);
      const nr = r + v * adv * 0.22;
      const nc = c + u * adv * 0.22;
      this._windLife[i] -= dt * 36.0;

      if (
        this._windLife[i] <= 0 ||
        nr < 0.2 || nr > rows - 1.2 ||
        nc < 0.2 || nc > cols - 1.2 ||
        speed < 0.15
      ) {
        r = Math.random() * (rows - 1);
        c = Math.random() * (cols - 1);
        this._windR[i] = r;
        this._windC[i] = c;
        this._windLife[i] = 35 + Math.random() * 55;
        for (let s = 0; s < ptsPerLine; s++) {
          this._windTrailR[base + s] = r;
          this._windTrailC[base + s] = c;
        }
      } else {
        this._windR[i] = nr;
        this._windC[i] = nc;
        this._windTrailR[base] = nr;
        this._windTrailC[base] = nc;
      }

      // Color por velocidad: brisa = marfil alpino; ráfaga crítica >= 7 m/s = champán dorado cálido
      const fastT = smoothstep(4.0, 9.5, speed);
      const cr = lerp(0.88, 0.98, fastT);
      const cg = lerp(0.92, 0.78, fastT);
      const cb = lerp(0.96, 0.44, fastT);

      for (let s = 0; s < WIND_SEGMENTS; s++) {
        const rA = this._windTrailR[base + s];
        const cA = this._windTrailC[base + s];
        const rB = this._windTrailR[base + s + 1];
        const cB = this._windTrailC[base + s + 1];

        const elevA = this._sampleHiDemElev(rA, cA) + 215;
        const elevB = this._sampleHiDemElev(rB, cB) + 215;

        const outIdx = (i * WIND_SEGMENTS + s) * 6;
        posArr[outIdx] = this._gridToWorldX(cA);
        posArr[outIdx + 1] = elevA * ELEV_SCALE;
        posArr[outIdx + 2] = this._gridToWorldZ(rA);
        posArr[outIdx + 3] = this._gridToWorldX(cB);
        posArr[outIdx + 4] = elevB * ELEV_SCALE;
        posArr[outIdx + 5] = this._gridToWorldZ(rB);

        const b0 = lerp(1.0, 0.18, s / WIND_SEGMENTS);
        const b1 = lerp(1.0, 0.18, (s + 1) / WIND_SEGMENTS);
        colArr[outIdx] = cr * b0;
        colArr[outIdx + 1] = cg * b0;
        colArr[outIdx + 2] = cb * b0;
        colArr[outIdx + 3] = cr * b1;
        colArr[outIdx + 4] = cg * b1;
        colArr[outIdx + 5] = cb * b1;
      }
    }

    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;
  }

  // ── Capítulo 7: 9 balizas COER/SERNANP doradas + arcos hacia focos críticos ─
  _buildCoerNetwork(snapshot) {
    this._clearGroup(this.coerGroup);
    this.beaconMats.length = 0;
    this.arcMats.length = 0;
    this.plinthMats.length = 0;

    const bases = snapshot.bases || [];
    if (!bases.length) return;

    const plinthGeo = new THREE.CylinderGeometry(0.16, 0.22, 0.24, 6);
    const ringGeo = new THREE.RingGeometry(0.28, 0.36, 24);
    ringGeo.rotateX(-Math.PI * 0.5);
    const beamGeo = new THREE.CylinderGeometry(0.032, 0.095, 3.2, 10, 1, true);
    beamGeo.translate(0, 1.6, 0);

    const cellCounts = new Map();
    const basePositions = [];

    for (let i = 0; i < bases.length; i++) {
      const b = bases[i];
      const key = `${b.row}_${b.col}`;
      const dup = cellCounts.get(key) || 0;
      cellCounts.set(key, dup + 1);

      const jitterAngle = dup * 2.15;
      const jitterR = dup > 0 ? 0.22 : 0.0;
      const wx = this._gridToWorldX(b.col) + Math.cos(jitterAngle) * jitterR;
      const wz = this._gridToWorldZ(b.row) + Math.sin(jitterAngle) * jitterR;
      const wy = this._sampleHiDemElev(b.row, b.col) * ELEV_SCALE;
      basePositions.push({ base: b, x: wx, y: wy, z: wz });

      const plinthMat = new THREE.MeshStandardMaterial({
        color: 0xe2be63,
        roughness: 0.34,
        metalness: 0.45,
        transparent: true,
        opacity: 0,
      });
      this.plinthMats.push(plinthMat);
      const plinth = new THREE.Mesh(plinthGeo, plinthMat);
      plinth.position.set(wx, wy + 0.12, wz);
      this.coerGroup.add(plinth);

      const ringMat = new THREE.MeshBasicMaterial({
        color: 0xe2be63,
        transparent: true,
        opacity: 0,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      this.plinthMats.push(ringMat);
      const ring = new THREE.Mesh(ringGeo, ringMat);
      ring.position.set(wx, wy + 0.09, wz);
      this.coerGroup.add(ring);

      const beamMat = new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide,
        uniforms: {
          uColor: { value: new THREE.Color('#E2BE63') },
          uOpacity: { value: 0 },
          uTime: { value: 0 },
        },
        vertexShader: BEACON_VERTEX_SHADER,
        fragmentShader: BEACON_FRAGMENT_SHADER,
      });
      this.beaconMats.push(beamMat);
      const beam = new THREE.Mesh(beamGeo, beamMat);
      beam.position.set(wx, wy + 0.14, wz);
      beam.renderOrder = 4;
      this.coerGroup.add(beam);
    }

    const fireField = snapshot.fire_peak && snapshot.fire_peak.fire_3km;
    if (!fireField) return;

    const candidates = [];
    for (let r = 2; r < this.rows - 2; r++) {
      for (let c = 2; c < this.cols - 2; c++) {
        const val = fireField[r][c];
        if (val >= 68) candidates.push({ r, c, val });
      }
    }
    candidates.sort((a, b) => b.val - a.val);

    const selectedHotspots = [];
    for (let i = 0; i < candidates.length && selectedHotspots.length < 6; i++) {
      const cand = candidates[i];
      let farEnough = true;
      for (let j = 0; j < selectedHotspots.length; j++) {
        if (Math.hypot(cand.r - selectedHotspots[j].r, cand.c - selectedHotspots[j].c) < 7.5) {
          farEnough = false;
          break;
        }
      }
      if (farEnough) selectedHotspots.push(cand);
    }

    const hasQuilcay = selectedHotspots.some((h) => Math.hypot(h.r - 29, h.c - 24) < 6);
    if (!hasQuilcay && selectedHotspots.length < 7) {
      selectedHotspots.push({ r: 29, c: 24, val: fireField[29] ? fireField[29][24] : 72 });
    }

    const hotspotPinGeo = new THREE.OctahedronGeometry(0.17, 0);

    for (let i = 0; i < selectedHotspots.length; i++) {
      const hs = selectedHotspots[i];
      const hx = this._gridToWorldX(hs.c);
      const hz = this._gridToWorldZ(hs.r);
      const hy = this._sampleHiDemElev(hs.r, hs.c) * ELEV_SCALE;

      let bestBase = basePositions[0];
      let bestDist = Infinity;
      for (let j = 0; j < basePositions.length; j++) {
        const bp = basePositions[j];
        const d = Math.hypot(bp.x - hx, bp.z - hz);
        if (d > 0.6 && d < bestDist) {
          bestDist = d;
          bestBase = bp;
        }
      }

      const start = new THREE.Vector3(bestBase.x, bestBase.y + 0.35, bestBase.z);
      const end = new THREE.Vector3(hx, hy + 0.25, hz);
      const mid = new THREE.Vector3(
        (start.x + end.x) * 0.5,
        Math.max(start.y, end.y) + clamp(bestDist * 0.34, 1.8, 4.9),
        (start.z + end.z) * 0.5
      );

      const curve = new THREE.QuadraticBezierCurve3(start, mid, end);
      const segs = 36;
      const pts = curve.getPoints(segs);
      const arcPos = new Float32Array((segs + 1) * 3);
      const arcT = new Float32Array(segs + 1);
      for (let k = 0; k <= segs; k++) {
        arcPos[k * 3] = pts[k].x;
        arcPos[k * 3 + 1] = pts[k].y;
        arcPos[k * 3 + 2] = pts[k].z;
        arcT[k] = k / segs;
      }

      const arcGeo = new THREE.BufferGeometry();
      arcGeo.setAttribute('position', new THREE.BufferAttribute(arcPos, 3));
      arcGeo.setAttribute('aT', new THREE.BufferAttribute(arcT, 1));

      const arcMat = new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        uniforms: {
          uBaseColor: { value: new THREE.Color('#E2BE63') },
          uHotspotColor: { value: new THREE.Color('#E5484D') },
          uOpacity: { value: 0 },
          uTime: { value: 0 },
          uPhase: { value: i * 0.19 },
        },
        vertexShader: ARC_VERTEX_SHADER,
        fragmentShader: ARC_FRAGMENT_SHADER,
      });
      this.arcMats.push(arcMat);
      const arcLine = new THREE.Line(arcGeo, arcMat);
      arcLine.renderOrder = 4;
      this.coerGroup.add(arcLine);

      const pinMat = new THREE.MeshBasicMaterial({ color: 0xe5484d, transparent: true, opacity: 0 });
      this.plinthMats.push(pinMat);
      const pin = new THREE.Mesh(hotspotPinGeo, pinMat);
      pin.position.set(hx, hy + 0.24, hz);
      this.coerGroup.add(pin);
    }
  }

  // ── Etiquetas 3D de cumbres, sectores PNH y ciudades ─────────────────────
  _buildLabels(landmarks) {
    this._labelItems.length = 0;
    this._labelOrder.length = 0;
    if (!this.labelLayer) return;

    this.labelLayer.innerHTML = '';

    const basePriorityMap = {
      huascaran: 100,
      alpamayo: 84,
      pnh_quilcayhuanca: 78,
      pnh_llanganuco: 76,
      huaraz: 74,
      pastoruri: 68,
      caraz: 56,
      chacas: 52,
    };

    for (let i = 0; i < landmarks.length; i++) {
      const lm = landmarks[i];
      const kind = lm.kind || 'peak';
      const el = document.createElement('div');
      el.className = `peak-tag peak-tag--${kind}`;
      el.dataset.landmarkId = lm.id || `lm-${i}`;
      el.style.opacity = '0';

      const plateEl = document.createElement('span');
      plateEl.className = 'peak-tag__plate';

      const nameEl = document.createElement('span');
      nameEl.className = 'peak-tag__name';
      nameEl.textContent = lm.name || '';

      const elevEl = document.createElement('span');
      elevEl.className = 'peak-tag__elev';
      elevEl.textContent = lm.elev_label || `${Math.round(lm.dem_m || 0)} M`;

      plateEl.append(nameEl, elevEl);

      const lineEl = document.createElement('span');
      lineEl.className = 'peak-tag__line';
      lineEl.setAttribute('aria-hidden', 'true');

      const dotEl = document.createElement('span');
      dotEl.className = 'peak-tag__dot';
      dotEl.setAttribute('aria-hidden', 'true');

      el.append(plateEl, lineEl, dotEl);
      this.labelLayer.appendChild(el);

      const wx = this._gridToWorldX(lm.col);
      const wz = this._gridToWorldZ(lm.row);
      const hiElevM = this._sampleHiDemElev(lm.row, lm.col);
      const wy = Math.max(hiElevM, lm.dem_m || 0) * ELEV_SCALE + 0.14;

      const boxW = Math.max(78, el.offsetWidth || (lm.name ? lm.name.length * 7.5 + 24 : 96));
      const boxH = Math.max(46, el.offsetHeight || 54);

      this._labelItems.push({
        id: lm.id || '',
        kind,
        el,
        lineEl,
        worldPos: new THREE.Vector3(wx, wy, wz),
        basePriority: basePriorityMap[lm.id] || (kind === 'peak' ? 80 : kind === 'pnh' ? 70 : 55),
        priority: 0,
        boxW,
        boxH,
        sx: 0,
        sy: 0,
        rx: 0,
        ry: 0,
        alpha: 0,
        visible: false,
        lastX: -9999,
        lastY: -9999,
        lastAlpha: -1,
        lastLineH: 24,
      });
      this._labelOrder.push(i);
    }
  }

  _updateLabels() {
    const items = this._labelItems;
    const count = items.length;
    if (!count || !this.labelLayer) return;

    const w = this._width;
    const h = this._height;
    if (w <= 0 || h <= 0) return;

    const p = this.currentProgress;
    const panelActiveDesktop = this.panelOpen && !this.freeFlight && w >= 900 && p >= 0.09;
    const panelActiveMobile = this.panelOpen && !this.freeFlight && w < 900 && p >= 0.09;
    const heroActive = p < 0.095 && !this.freeFlight;
    const stage = this.activeStageIdx;

    for (let i = 0; i < count; i++) {
      const it = items[i];
      this._projVec.copy(it.worldPos);
      this._projVec.project(this.camera);

      if (this._projVec.z < -1 || this._projVec.z > 1) {
        it.visible = false;
        it.alpha = 0;
        continue;
      }

      const sx = (this._projVec.x * 0.5 + 0.5) * w;
      const sy = (-this._projVec.y * 0.5 + 0.5) * h;

      const topLimit = Math.max(76, h * 0.12);
      const botLimit = Math.min(h - 72, h * 0.86);
      const rightLimit = Math.min(w - 76, w * 0.91);
      const leftEdgeLimit = 28 + it.boxW * 0.5;
      if (
        sx < leftEdgeLimit ||
        sx > rightLimit ||
        sx + it.boxW * 0.5 > w * 0.94 ||
        sy < topLimit ||
        sy - it.boxH < h * 0.08 ||
        sy > botLimit
      ) {
        it.visible = false;
        it.alpha = 0;
        continue;
      }

      let alpha = 0.96;

      if (panelActiveDesktop) {
        const leftLimit = w * 0.48;
        if (sx < leftLimit || sx - it.boxW * 0.5 < w * 0.435) {
          it.visible = false;
          it.alpha = 0;
          continue;
        }
        alpha = lerp(0.88, 1.0, smoothstep(leftLimit, w * 0.54, sx));
      }

      if (heroActive) {
        if (sx < w * 0.46 && sy < h * 0.68) {
          it.visible = false;
          it.alpha = 0;
          continue;
        }
        if (sy < h * 0.72) {
          alpha = lerp(0.88, 1.0, smoothstep(w * 0.46, w * 0.52, sx));
        }
      }

      if (panelActiveMobile && sy > h * 0.54) {
        it.visible = false;
        it.alpha = 0;
        continue;
      }

      let prio = it.basePriority;
      if (stage === 6 && (it.id === 'huaraz' || it.id === 'pnh_quilcayhuanca')) prio += 28;
      if ((stage === 3 || stage === 4) && it.kind === 'pnh') prio += 16;
      if (stage === 7 && (it.id === 'huascaran' || it.id === 'alpamayo')) prio += 20;

      it.sx = sx;
      it.sy = sy;
      it.rx = sx;
      it.ry = sy;
      it.priority = prio;
      it.alpha = alpha;
      it.visible = true;
    }

    const order = this._labelOrder;
    for (let i = 1; i < count; i++) {
      const key = order[i];
      const keyPrio = items[key].priority;
      let j = i - 1;
      while (j >= 0 && items[order[j]].priority < keyPrio) {
        order[j + 1] = order[j];
        j--;
      }
      order[j + 1] = key;
    }

    for (let pass = 0; pass < 2; pass++) {
      for (let aIdx = 0; aIdx < count; aIdx++) {
        const a = items[order[aIdx]];
        if (!a.visible) continue;
        const aCenterY = a.ry - a.boxH * 0.55;
        for (let bIdx = aIdx + 1; bIdx < count; bIdx++) {
          const b = items[order[bIdx]];
          if (!b.visible) continue;
          const bCenterY = b.ry - b.boxH * 0.55;
          const minDx = (a.boxW + b.boxW) * 0.54;
          const minDy = (a.boxH + b.boxH) * 0.54;
          const dx = b.rx - a.rx;
          const dy = bCenterY - aCenterY;
          if (Math.abs(dx) < minDx && Math.abs(dy) < minDy) {
            const pushY = (minDy - Math.abs(dy)) * 0.55;
            const dirY = dy >= 0 ? 1 : -1;
            b.ry = clamp(b.ry + dirY * pushY, a.sy - 26, h - 68);
            if (Math.abs(b.ry - b.sy) > 22) {
              b.ry = b.sy + Math.sign(b.ry - b.sy) * 22;
            }
          }
        }
      }
    }

    for (let aIdx = 0; aIdx < count; aIdx++) {
      const a = items[order[aIdx]];
      if (!a.visible) continue;
      const aCenterY = a.ry - a.boxH * 0.55;
      for (let bIdx = aIdx + 1; bIdx < count; bIdx++) {
        const b = items[order[bIdx]];
        if (!b.visible) continue;
        const bCenterY = b.ry - b.boxH * 0.55;
        const minDx = (a.boxW + b.boxW) * 0.52;
        const minDy = (a.boxH + b.boxH) * 0.52;
        if (Math.abs(b.rx - a.rx) < minDx && Math.abs(bCenterY - aCenterY) < minDy) {
          b.visible = false;
          b.alpha = 0;
        }
      }
    }

    for (let i = 0; i < count; i++) {
      const it = items[i];
      const targetAlpha = it.visible ? clamp01(it.alpha) : 0;
      if (Math.abs(targetAlpha - it.lastAlpha) > 0.015) {
        it.el.style.opacity = targetAlpha.toFixed(2);
        it.lastAlpha = targetAlpha;
      }
      if (it.visible) {
        const lift = clamp(it.sy - it.ry, -8, 22);
        const lineH = Math.round(clamp(24 + lift, 14, 44));
        if (lineH !== it.lastLineH) {
          it.lineEl.style.height = `${lineH}px`;
          it.lastLineH = lineH;
        }
        if (Math.abs(it.sx - it.lastX) > 0.25 || Math.abs(it.sy - it.lastY) > 0.25) {
          it.el.style.transform = `translate3d(${it.sx.toFixed(1)}px, ${it.sy.toFixed(1)}px, 0) translate(-50%, -100%)`;
          it.lastX = it.sx;
          it.lastY = it.sy;
        }
      }
    }
  }

  // ── API Pública del Contrato ─────────────────────────────────────────────
  setScrollProgress(p) {
    this.targetProgress = clamp01(Number.isFinite(p) ? p : 0);
    if (this._reducedMotion) {
      this.currentProgress = this.targetProgress;
    }
  }

  setScrollVelocity(v) {
    if (this._reducedMotion) {
      this._targetScrollVel = 0;
      return;
    }
    this._targetScrollVel = clamp(Number.isFinite(v) ? v : 0, -60, 60);
  }

  setResolutionOverride(mode) {
    this.resolutionOverride = (mode === 'gfs27' || mode === 'model3') ? mode : null;
  }

  setPanelOpen(isOpen) {
    this.panelOpen = Boolean(isOpen);
  }

  setFreeFlight(enabled) {
    const next = Boolean(enabled);
    if (next === this.freeFlight) return;
    this.freeFlight = next;

    if (next) {
      this.controls.target.copy(this._camTarget);
      this.controls.enabled = true;
      this.controls.update();
    } else {
      this.controls.enabled = false;
      this._keys.w = this._keys.a = this._keys.s = this._keys.d = false;
      this._camPos.copy(this.camera.position);
      this._camTarget.copy(this.controls.target);
    }
  }

  getTelemetry() {
    const cameraAltM = Math.round(clamp(this.camera.position.y / ELEV_SCALE, 350, 18000));
    return {
      cameraAltM,
      windIntensity01: Number(clamp01(this._windIntensity01).toFixed(3)),
      activeStageIdx: this.activeStageIdx,
    };
  }

  _computeStageIdx(p) {
    for (let i = 0; i < STAGE_BOUNDS.length; i++) {
      if (p < STAGE_BOUNDS[i]) return i;
    }
    return 7;
  }

  _sampleAtmosphere(p) {
    const kfs = ATMO_KEYFRAMES;
    let i0 = 0;
    let i1 = kfs.length - 1;
    for (let i = 0; i < kfs.length - 1; i++) {
      if (p >= kfs[i].p && p <= kfs[i + 1].p) {
        i0 = i;
        i1 = i + 1;
        break;
      }
    }
    const a = kfs[i0];
    const b = kfs[i1];
    const span = Math.max(1e-5, b.p - a.p);
    const t = smoothstep(0, 1, (p - a.p) / span);
    const out = this._atmo;

    out.zenith.copy(a.zenith).lerp(b.zenith, t);
    out.midSky.copy(a.midSky).lerp(b.midSky, t);
    out.horizon.copy(a.horizon).lerp(b.horizon, t);
    out.ground.copy(a.ground).lerp(b.ground, t);
    out.fog.copy(a.fog).lerp(b.fog, t);
    out.fogDensity = lerp(a.fogDensity, b.fogDensity, t);
    out.sunDir.copy(a.sunDir).lerp(b.sunDir, t).normalize();
    out.sunColor.copy(a.sunColor).lerp(b.sunColor, t);
    out.sunIntensity = lerp(a.sunIntensity, b.sunIntensity, t);
    out.skyAmbient.copy(a.skyAmbient).lerp(b.skyAmbient, t);
    out.groundAmbient.copy(a.groundAmbient).lerp(b.groundAmbient, t);
    out.rimColor.copy(a.rimColor).lerp(b.rimColor, t);
    out.rimIntensity = lerp(a.rimIntensity, b.rimIntensity, t);
    out.mistColor.copy(a.mistColor).lerp(b.mistColor, t);
    out.mistOpacity = lerp(a.mistOpacity, b.mistOpacity, t);
    out.starOpacity = lerp(a.starOpacity, b.starOpacity, t);
    out.sunGlow = lerp(a.sunGlow, b.sunGlow, t);
    out.alpenglow = lerp(a.alpenglow, b.alpenglow, t);
    out.cirrusOpacity = lerp(a.cirrusOpacity, b.cirrusOpacity, t);
  }

  _applyAtmoAndMorph(p, dt) {
    this.activeStageIdx = this._computeStageIdx(p);
    this._sampleAtmosphere(p);
    const atmo = this._atmo;

    // Morph continuo a lo largo de los 8 capítulos:
    // Ch2 [0.11–0.23]: GFS 27 km | Ch3 [0.23–0.36]: Helada -> Incendio + Pavesas
    // Ch4 [0.36–0.50]: Arquitectura 3 km Dual | Ch5 [0.50–0.63]: Física 3 km + Viento + Curvas 500m
    // Ch6 [0.63–0.76]: Validación 00 UTC + Curvas | Ch7 [0.76–0.88]: Despacho COER + Balizas/Arcos
    // Ch8 [0.88–1.00]: Impacto Áncash (Amanecer limpio en el Huascarán)
    let targetGfs = smoothstep(0.09, 0.15, p) * (1.0 - smoothstep(0.20, 0.25, p));
    let targetFrost = smoothstep(0.21, 0.255, p) * (1.0 - smoothstep(0.295, 0.34, p)) * 0.96;
    let targetFire = smoothstep(0.285, 0.33, p) * (1.0 - smoothstep(0.365, 0.40, p)) * 0.96;
    let targetDual = smoothstep(0.355, 0.40, p) * (1.0 - smoothstep(0.61, 0.66, p)) * 0.94;
    let targetTac = smoothstep(0.62, 0.67, p) * (1.0 - smoothstep(0.85, 0.90, p)) * 0.90;
    let targetContour = smoothstep(0.49, 0.54, p) * (1.0 - smoothstep(0.86, 0.91, p)) * 0.92;
    let targetCoer = smoothstep(0.74, 0.79, p) * (1.0 - smoothstep(0.86, 0.91, p));
    let targetEmber = Math.max(
      smoothstep(0.29, 0.34, p) * (1.0 - smoothstep(0.38, 0.42, p)) * 0.92,
      smoothstep(0.50, 0.55, p) * (1.0 - smoothstep(0.62, 0.66, p)) * 0.58
    );

    let targetWindOp = 0.24;
    let targetWindGfs = 0.0;
    let targetWindAudio = 0.28;

    if (p < 0.11) {
      targetWindOp = 0.22;
      targetWindAudio = 0.26;
    } else if (p < 0.23) {
      targetWindOp = 0.16;
      targetWindGfs = 1.0;
      targetWindAudio = 0.16;
    } else if (p < 0.36) {
      const f = clamp01((p - 0.23) / 0.13);
      targetWindOp = lerp(0.30, 0.58, f);
      targetWindAudio = lerp(0.34, 0.66, f);
    } else if (p < 0.63) {
      targetWindOp = 0.88;
      targetWindAudio = 0.88;
    } else if (p < 0.76) {
      targetWindOp = 0.44;
      targetWindAudio = 0.46;
    } else if (p < 0.88) {
      targetWindOp = 0.38;
      targetWindAudio = 0.58;
    } else {
      targetWindOp = 0.32;
      targetWindAudio = 0.40;
    }

    const inDataChapters = p >= 0.09 && p <= 0.89;
    if (this.resolutionOverride === 'gfs27') {
      targetGfs = 1.0;
      targetDual = 0.0;
      targetFrost = 0.0;
      targetFire = 0.0;
      targetTac = 0.0;
      targetContour = 0.0;
      targetEmber = 0.0;
      targetWindOp = 0.24;
      targetWindGfs = 1.0;
      targetWindAudio = 0.20;
    } else if (this.resolutionOverride === 'model3' && inDataChapters) {
      targetGfs = 0.0;
      if (this.activeStageIdx === 1 || this.activeStageIdx === 3 || this.activeStageIdx === 4) {
        targetDual = Math.max(targetDual, 0.94);
        targetWindOp = Math.max(targetWindOp, 0.88);
        targetWindGfs = 0.0;
        targetWindAudio = Math.max(targetWindAudio, 0.88);
      }
    }

    const dampLambda = this._reducedMotion ? 32 : 7.5;
    const stepDt = Math.min(dt, 0.1);
    this._gfsMorph = THREE.MathUtils.damp(this._gfsMorph, targetGfs, dampLambda, stepDt);
    this._frostWeight = THREE.MathUtils.damp(this._frostWeight, targetFrost, dampLambda, stepDt);
    this._fireWeight = THREE.MathUtils.damp(this._fireWeight, targetFire, dampLambda, stepDt);
    this._dualWeight = THREE.MathUtils.damp(this._dualWeight, targetDual, dampLambda, stepDt);
    this._tacticalWeight = THREE.MathUtils.damp(this._tacticalWeight, targetTac, dampLambda, stepDt);
    this._contourWeight = THREE.MathUtils.damp(this._contourWeight, targetContour, dampLambda, stepDt);
    this._coerOpacity = THREE.MathUtils.damp(this._coerOpacity, targetCoer, dampLambda, stepDt);
    this._emberOpacity = THREE.MathUtils.damp(this._emberOpacity, targetEmber, dampLambda, stepDt);
    this._windOpacity = THREE.MathUtils.damp(this._windOpacity, targetWindOp, dampLambda, stepDt);
    this._windGfsBlend = THREE.MathUtils.damp(this._windGfsBlend, targetWindGfs, dampLambda, stepDt);
    this._windIntensity01 = THREE.MathUtils.damp(this._windIntensity01, targetWindAudio, 5.5, stepDt);

    this.scene.fog.color.copy(atmo.fog);
    this.scene.fog.density = atmo.fogDensity;

    this.hemiLight.color.copy(atmo.skyAmbient);
    this.hemiLight.groundColor.copy(atmo.groundAmbient);
    this.dirLight.color.copy(atmo.sunColor);
    this.dirLight.intensity = atmo.sunIntensity;
    this.dirLight.position.copy(atmo.sunDir).multiplyScalar(38);

    const animT = this._reducedMotion ? 0 : this._elapsed;

    if (this.skyMat) {
      const u = this.skyMat.uniforms;
      u.uZenithColor.value.copy(atmo.zenith);
      u.uMidSkyColor.value.copy(atmo.midSky);
      u.uHorizonColor.value.copy(atmo.horizon);
      u.uGroundColor.value.copy(atmo.ground);
      u.uSunDir.value.copy(atmo.sunDir);
      u.uSunColor.value.copy(atmo.sunColor);
      u.uSunGlow.value = atmo.sunGlow;
      u.uStarOpacity.value = atmo.starOpacity;
      u.uCirrusOpacity.value = atmo.cirrusOpacity;
      u.uTime.value = animT;
    }

    if (this.terrainMat) {
      const u = this.terrainMat.uniforms;
      u.uGfsMorph.value = this._gfsMorph;
      u.uFrostWeight.value = this._frostWeight;
      u.uFireWeight.value = this._fireWeight;
      u.uDualWeight.value = this._dualWeight;
      u.uTacticalWeight.value = this._tacticalWeight;
      u.uContourWeight.value = this._contourWeight;
      u.uAlpenglow.value = atmo.alpenglow;
      u.uSunDir.value.copy(atmo.sunDir);
      u.uSunColor.value.copy(atmo.sunColor);
      u.uSunIntensity.value = atmo.sunIntensity;
      u.uSkyAmbient.value.copy(atmo.skyAmbient);
      u.uGroundAmbient.value.copy(atmo.groundAmbient);
      u.uRimColor.value.copy(atmo.rimColor);
      u.uRimIntensity.value = atmo.rimIntensity;
      u.uFogColor.value.copy(atmo.fog);
      u.uFogDensity.value = atmo.fogDensity;
      u.uZenithColor.value.copy(atmo.zenith);
      u.uMidSkyColor.value.copy(atmo.midSky);
      u.uHorizonColor.value.copy(atmo.horizon);
      u.uGroundColor.value.copy(atmo.ground);
      u.uSunGlow.value = atmo.sunGlow;
    }

    if (this.skirtMat) {
      const su = this.skirtMat.uniforms;
      su.uGfsMorph.value = this._gfsMorph;
      su.uFogColor.value.copy(atmo.fog);
      su.uFogDensity.value = atmo.fogDensity;
      su.uZenithColor.value.copy(atmo.zenith);
      su.uMidSkyColor.value.copy(atmo.midSky);
      su.uHorizonColor.value.copy(atmo.horizon);
      su.uGroundColor.value.copy(atmo.ground);
      su.uSunDir.value.copy(atmo.sunDir);
      su.uSunColor.value.copy(atmo.sunColor);
      su.uSunGlow.value = atmo.sunGlow;
    }

    for (let i = 0; i < this.mistMeshes.length; i++) {
      const m = this.mistMeshes[i];
      const ud = m.userData;
      const mu = this.mistMats[i].uniforms;
      mu.uMistColor.value.copy(atmo.mistColor);
      mu.uShadowColor.value.copy(atmo.groundAmbient).lerp(atmo.skyAmbient, 0.44);
      mu.uSunColor.value.copy(atmo.sunColor);
      mu.uSunDir.value.copy(atmo.sunDir);
      mu.uOpacity.value = atmo.mistOpacity * ud.opMul;
      mu.uTime.value = animT;
      mu.uScrollDrift.value = this._scrollDrift;
      if (!this._reducedMotion) {
        m.position.x = ud.baseX + Math.sin(this._elapsed * 0.06 + i * 1.9) * 1.25;
        m.position.z = ud.baseZ + Math.cos(this._elapsed * 0.05 + i * 1.5) * 1.45;
      }
    }

    if (this.moteMat) {
      this.moteMat.uniforms.uOpacity.value = lerp(0.48, 0.22, this._gfsMorph);
      this.moteMat.uniforms.uColor.value.copy(atmo.mistColor).lerp(atmo.sunColor, 0.24);
    }

    if (this.windMat) {
      this.windMat.opacity = this._windOpacity;
    }

    const showCoer = this._coerOpacity > 0.01;
    this.coerGroup.visible = showCoer;
    if (showCoer) {
      for (let i = 0; i < this.beaconMats.length; i++) {
        this.beaconMats[i].uniforms.uOpacity.value = this._coerOpacity;
        this.beaconMats[i].uniforms.uTime.value = animT;
      }
      for (let i = 0; i < this.arcMats.length; i++) {
        this.arcMats[i].uniforms.uOpacity.value = this._coerOpacity;
        this.arcMats[i].uniforms.uTime.value = animT;
      }
      for (let i = 0; i < this.plinthMats.length; i++) {
        this.plinthMats[i].opacity = this._coerOpacity * 0.94;
      }
    }
  }

  _evaluateCameraSpline(p, outPos, outTarget) {
    this.posCurve.getPoint(p, outPos);
    this.targetCurve.getPoint(p, outTarget);

    if (this._panelOffsetMix > 0.005) {
      this._viewDir.subVectors(outTarget, outPos);
      const dist = this._viewDir.length();
      if (dist > 0.001) {
        this._viewDir.multiplyScalar(1 / dist);
        this._rightVec.crossVectors(this._viewDir, this._upVec).normalize();
        const heroWeight = 1.0 - smoothstep(0.05, 0.11, p);
        const shiftFactor = lerp(0.155, 0.075, heroWeight);
        const shift = dist * shiftFactor * this._panelOffsetMix;
        outTarget.addScaledVector(this._rightVec, -shift);
      }
    }
  }

  _updateFreeFlightWASD(dt) {
    const k = this._keys;
    if (!k.w && !k.a && !k.s && !k.d) return;

    this._fwdVec.subVectors(this.controls.target, this.camera.position);
    this._fwdVec.y = 0;
    if (this._fwdVec.lengthSq() < 1e-6) return;
    this._fwdVec.normalize();
    this._rightVec.crossVectors(this._fwdVec, this._upVec).normalize();

    const moveSpeed = 16.0 * Math.min(dt, 0.05);
    this._wasdDelta.set(0, 0, 0);
    if (k.w) this._wasdDelta.addScaledVector(this._fwdVec, moveSpeed);
    if (k.s) this._wasdDelta.addScaledVector(this._fwdVec, -moveSpeed);
    if (k.d) this._wasdDelta.addScaledVector(this._rightVec, moveSpeed);
    if (k.a) this._wasdDelta.addScaledVector(this._rightVec, -moveSpeed);

    this.camera.position.add(this._wasdDelta);
    this.controls.target.add(this._wasdDelta);

    this.camera.position.x = clamp(this.camera.position.x, -46, 46);
    this.camera.position.z = clamp(this.camera.position.z, -52, 52);
    const floorY = this._sampleWorldTerrainY(this.camera.position.x, this.camera.position.z) + 1.35;
    this.camera.position.y = clamp(this.camera.position.y, floorY, 46);
  }

  _startLoop() {
    if (this._rafId !== null || this._disposed || this._isHidden) return;
    this._lastTime = performance.now();
    this._rafId = requestAnimationFrame(this._onFrame);
  }

  _stopLoop() {
    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
  }

  _onFrame = (now) => {
    if (this._disposed || this._isHidden) {
      this._rafId = null;
      return;
    }
    this._rafId = requestAnimationFrame(this._onFrame);

    const dt = Math.min((now - this._lastTime) * 0.001, 0.1);
    this._lastTime = now;
    this._elapsed += dt;

    if (this._reducedMotion) {
      this.currentProgress = this.targetProgress;
      this._scrollVel = 0;
      this._targetScrollVel = 0;
    } else {
      this.currentProgress = THREE.MathUtils.damp(this.currentProgress, this.targetProgress, 6.2, dt);
      this._scrollVel = THREE.MathUtils.damp(this._scrollVel, this._targetScrollVel, 6.5, dt);
      this._targetScrollVel = THREE.MathUtils.damp(this._targetScrollVel, 0, 4.2, dt);
      this._scrollDrift += this._scrollVel * dt * 0.28;
    }

    const wantOffset = !this.freeFlight && this._width >= 900 && (this.panelOpen || this.currentProgress < 0.095);
    this._panelOffsetMix = THREE.MathUtils.damp(
      this._panelOffsetMix,
      wantOffset ? 1.0 : 0.0,
      this._reducedMotion ? 32 : 5.5,
      dt
    );

    this._applyAtmoAndMorph(this.currentProgress, dt);

    if (this.freeFlight) {
      this._updateFreeFlightWASD(dt);
      this.controls.update();
      const floorY = this._sampleWorldTerrainY(this.camera.position.x, this.camera.position.z) + 1.1;
      if (this.camera.position.y < floorY) this.camera.position.y = floorY;
      this._camPos.copy(this.camera.position);
      this._camTarget.copy(this.controls.target);
    } else {
      this._evaluateCameraSpline(this.currentProgress, this._desiredPos, this._desiredTarget);
      if (this._reducedMotion) {
        this._camPos.copy(this._desiredPos);
        this._camTarget.copy(this._desiredTarget);
      } else {
        const camLambda = 5.4;
        this._camPos.x = THREE.MathUtils.damp(this._camPos.x, this._desiredPos.x, camLambda, dt);
        this._camPos.y = THREE.MathUtils.damp(this._camPos.y, this._desiredPos.y, camLambda, dt);
        this._camPos.z = THREE.MathUtils.damp(this._camPos.z, this._desiredPos.z, camLambda, dt);
        this._camTarget.x = THREE.MathUtils.damp(this._camTarget.x, this._desiredTarget.x, camLambda, dt);
        this._camTarget.y = THREE.MathUtils.damp(this._camTarget.y, this._desiredTarget.y, camLambda, dt);
        this._camTarget.z = THREE.MathUtils.damp(this._camTarget.z, this._desiredTarget.z, camLambda, dt);
      }
      this.camera.position.copy(this._camPos);
      this.camera.lookAt(this._camTarget);
    }

    if (this.skyMesh) {
      this.skyMesh.position.copy(this.camera.position);
    }

    this._stepWind(dt);
    this._stepMotes(dt);
    this._stepEmbers(dt);
    this._updateLabels();

    this.renderer.render(this.scene, this.camera);
  };

  _bindEvents() {
    this._onResize = () => {
      if (this._disposed || !this.canvas) return;
      const w = this.canvas.clientWidth || window.innerWidth;
      const h = this.canvas.clientHeight || window.innerHeight;
      if (!w || !h) return;
      this._width = w;
      this._height = h;
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.renderer.setPixelRatio(dpr);
      this.renderer.setSize(w, h, false);
      if (this.moteMat) this.moteMat.uniforms.uPixelRatio.value = dpr;
      if (this.emberMat) this.emberMat.uniforms.uPixelRatio.value = dpr;
    };

    this._onVisibilityChange = () => {
      this._isHidden = document.hidden;
      if (this._isHidden) this._stopLoop();
      else if (!this._disposed && this.snapshot) this._startLoop();
    };

    this._onKeyDown = (ev) => {
      if (!this.freeFlight) return;
      const tag = ev.target && ev.target.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      const k = ev.key.toLowerCase();
      if (k === 'w' || k === 'a' || k === 's' || k === 'd') this._keys[k] = true;
    };

    this._onKeyUp = (ev) => {
      const k = ev.key.toLowerCase();
      if (k === 'w' || k === 'a' || k === 's' || k === 'd') this._keys[k] = false;
    };

    this._onReducedMotionChange = (ev) => {
      this._reducedMotion = Boolean(ev.matches);
    };

    window.addEventListener('resize', this._onResize, { passive: true });
    document.addEventListener('visibilitychange', this._onVisibilityChange);
    window.addEventListener('keydown', this._onKeyDown);
    window.addEventListener('keyup', this._onKeyUp);
    if (this._reducedMotionMq && this._reducedMotionMq.addEventListener) {
      this._reducedMotionMq.addEventListener('change', this._onReducedMotionChange);
    }
    if (typeof ResizeObserver !== 'undefined' && this.canvas) {
      this._resizeObserver = new ResizeObserver(this._onResize);
      this._resizeObserver.observe(this.canvas);
    } else {
      this._resizeObserver = null;
    }
  }

  _disposeMesh(obj) {
    if (!obj) return;
    if (obj.parent) obj.parent.remove(obj);
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) {
      if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
      else obj.material.dispose();
    }
  }

  _clearGroup(group) {
    while (group.children.length > 0) {
      const child = group.children[0];
      group.remove(child);
      if (child.geometry) child.geometry.dispose();
      if (child.material) {
        if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
        else child.material.dispose();
      }
    }
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    this._stopLoop();
    window.removeEventListener('resize', this._onResize);
    document.removeEventListener('visibilitychange', this._onVisibilityChange);
    window.removeEventListener('keydown', this._onKeyDown);
    window.removeEventListener('keyup', this._onKeyUp);
    if (this._reducedMotionMq && this._reducedMotionMq.removeEventListener) {
      this._reducedMotionMq.removeEventListener('change', this._onReducedMotionChange);
    }
    if (this._resizeObserver) {
      this._resizeObserver.disconnect();
      this._resizeObserver = null;
    }
    if (this.controls) this.controls.dispose();
    if (this.labelLayer) this.labelLayer.innerHTML = '';
    this._labelItems.length = 0;
    this._labelOrder.length = 0;
    this.mistMeshes.length = 0;
    this.mistMats.length = 0;
    this.scene.traverse((obj) => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        mats.forEach((m) => {
          for (const key in m) {
            if (m[key] && m[key].isTexture) m[key].dispose();
          }
          if (m.uniforms) {
            for (const uk in m.uniforms) {
              if (m.uniforms[uk]?.value?.isTexture) m.uniforms[uk].value.dispose();
            }
          }
          m.dispose();
        });
      }
    });
    if (this.tex3km) this.tex3km.dispose();
    if (this.texGfs) this.texGfs.dispose();
    if (this.mistTexture) this.mistTexture.dispose();
    this.scene.clear();
    if (this.renderer) this.renderer.dispose();
  }
}
