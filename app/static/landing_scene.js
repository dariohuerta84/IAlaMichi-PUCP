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
const MOTE_COUNT = 260;       // 260 motas alpinas de nieve/escarcha reactivas al scroll
const EMBER_COUNT = 220;      // 220 partículas térmicas emergiendo sobre focos reales IFIA >= 60

// 12 capítulos técnicos (11 límites):
// [01 Alba Hero, 02 Biomas, 03 GFS 27km, 04 Helada IHA, 05 Falsas Alarmas, 06 Incendios IFIA,
//  07 Red FiLM 3km, 08 Física y Viento, 09 Spin-Up 00 UTC, 10 Simulador +6h, 11 Red COER, 12 Amanecer]
const STAGE_BOUNDS = [0.08, 0.16, 0.25, 0.33, 0.42, 0.50, 0.59, 0.67, 0.75, 0.84, 0.92];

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

// ── Claves de atmósfera e iluminación a lo largo de p ∈ [0, 1] (12 capítulos) ──
// Ciclo completo extendido: Alba dorada → Mañana azul → Pizarra → Medianoche estrellada
// → Pre-alba violeta → Tarde seca cobre → Mediodía nítido → Sol alto dorado → Crepúsculo acero
// → Ocaso carmesí → Hora azul táctica → Amanecer rosado-dorado
const ATMO_KEYFRAMES = [
  {
    // Ch 01 · Alba Dorada Andina (Hero + Biomas: flora en valles y nieve en cumbres)
    p: 0.00,
    zenith: new THREE.Color('#071D42'),
    midSky: new THREE.Color('#2B5D96'),
    horizon: new THREE.Color('#EBD2A4'),
    ground: new THREE.Color('#3D5B78'),
    fog: new THREE.Color('#95ACC2'),
    fogDensity: 0.0033,
    sunDir: new THREE.Vector3(0.84, 0.26, -0.34).normalize(),
    sunColor: new THREE.Color('#FFE8BE'),
    sunIntensity: 1.76,
    skyAmbient: new THREE.Color('#8FB8E3'),
    groundAmbient: new THREE.Color('#4B6784'),
    rimColor: new THREE.Color('#B4D4F5'),
    rimIntensity: 0.58,
    mistColor: new THREE.Color('#F5EFE2'),
    mistOpacity: 0.46,
    starOpacity: 0.0,
    sunGlow: 0.90,
    alpenglow: 0.76,
    cirrusOpacity: 0.34,
  },
  {
    // Ch 02 · Mañana Clara Andina (Gradiente Costa → Queñuales → Glaciares)
    p: 0.12,
    zenith: new THREE.Color('#082352'),
    midSky: new THREE.Color('#2B6CB0'),
    horizon: new THREE.Color('#D5E8F5'),
    ground: new THREE.Color('#3B627D'),
    fog: new THREE.Color('#8EB4CE'),
    fogDensity: 0.0031,
    sunDir: new THREE.Vector3(0.70, 0.48, -0.22).normalize(),
    sunColor: new THREE.Color('#FFF6E3'),
    sunIntensity: 1.82,
    skyAmbient: new THREE.Color('#95C4EB'),
    groundAmbient: new THREE.Color('#4D6E6B'),
    rimColor: new THREE.Color('#C0DFFA'),
    rimIntensity: 0.54,
    mistColor: new THREE.Color('#EFF5FA'),
    mistOpacity: 0.36,
    starOpacity: 0.0,
    sunGlow: 0.62,
    alpenglow: 0.34,
    cirrusOpacity: 0.30,
  },
  {
    // Ch 03 · Pizarra Fría Sinóptica (Problemática GFS 27 km)
    p: 0.205,
    zenith: new THREE.Color('#09182E'),
    midSky: new THREE.Color('#28466B'),
    horizon: new THREE.Color('#93A8BC'),
    ground: new THREE.Color('#2B3F56'),
    fog: new THREE.Color('#5A7088'),
    fogDensity: 0.0044,
    sunDir: new THREE.Vector3(-0.34, 0.60, 0.48).normalize(),
    sunColor: new THREE.Color('#D6E6F7'),
    sunIntensity: 1.40,
    skyAmbient: new THREE.Color('#789AC0'),
    groundAmbient: new THREE.Color('#3E546E'),
    rimColor: new THREE.Color('#93B5D9'),
    rimIntensity: 0.44,
    mistColor: new THREE.Color('#B2C4D6'),
    mistOpacity: 0.30,
    starOpacity: 0.04,
    sunGlow: 0.26,
    alpenglow: 0.08,
    cirrusOpacity: 0.22,
  },
  {
    // Ch 04 · Medianoche Estrellada Glaciar (Helada Nocturna IHA)
    p: 0.29,
    zenith: new THREE.Color('#040D20'),
    midSky: new THREE.Color('#0F2B54'),
    horizon: new THREE.Color('#4A7DB8'),
    ground: new THREE.Color('#1A304E'),
    fog: new THREE.Color('#2A4B72'),
    fogDensity: 0.0042,
    sunDir: new THREE.Vector3(0.36, 0.44, -0.66).normalize(),
    sunColor: new THREE.Color('#B5DBFF'),
    sunIntensity: 1.32,
    skyAmbient: new THREE.Color('#5F8FC7'),
    groundAmbient: new THREE.Color('#2D486A'),
    rimColor: new THREE.Color('#8AC3F8'),
    rimIntensity: 0.60,
    mistColor: new THREE.Color('#8BB7E0'),
    mistOpacity: 0.26,
    starOpacity: 0.68,
    sunGlow: 0.28,
    alpenglow: 0.04,
    cirrusOpacity: 0.14,
  },
  {
    // Ch 05 · Pre-Alba Violeta-Azul (Falsas Alarmas descartadas en Chacas / Chavín)
    p: 0.375,
    zenith: new THREE.Color('#0D1633'),
    midSky: new THREE.Color('#343F72'),
    horizon: new THREE.Color('#C59AB8'),
    ground: new THREE.Color('#2E3A5E'),
    fog: new THREE.Color('#666B92'),
    fogDensity: 0.0038,
    sunDir: new THREE.Vector3(0.76, 0.22, -0.42).normalize(),
    sunColor: new THREE.Color('#F2D4E2'),
    sunIntensity: 1.46,
    skyAmbient: new THREE.Color('#7F8FC4'),
    groundAmbient: new THREE.Color('#3E476B'),
    rimColor: new THREE.Color('#B8B2E6'),
    rimIntensity: 0.52,
    mistColor: new THREE.Color('#D4C4DC'),
    mistOpacity: 0.30,
    starOpacity: 0.24,
    sunGlow: 0.48,
    alpenglow: 0.42,
    cirrusOpacity: 0.24,
  },
  {
    // Ch 06 · Tarde Seca Cobre-Terracota (Incendios IFIA y Pavesas)
    p: 0.46,
    zenith: new THREE.Color('#131A2E'),
    midSky: new THREE.Color('#543E45'),
    horizon: new THREE.Color('#E39A60'),
    ground: new THREE.Color('#42343A'),
    fog: new THREE.Color('#84604E'),
    fogDensity: 0.0044,
    sunDir: new THREE.Vector3(-0.74, 0.26, 0.42).normalize(),
    sunColor: new THREE.Color('#FFBD7A'),
    sunIntensity: 1.66,
    skyAmbient: new THREE.Color('#9F7D6E'),
    groundAmbient: new THREE.Color('#4D404A'),
    rimColor: new THREE.Color('#C2989D'),
    rimIntensity: 0.46,
    mistColor: new THREE.Color('#E5C3A1'),
    mistOpacity: 0.26,
    starOpacity: 0.0,
    sunGlow: 0.78,
    alpenglow: 0.64,
    cirrusOpacity: 0.30,
  },
  {
    // Ch 07 · Mediodía Andino Nítido (Arquitectura IA FiLM 3 km + Switch)
    p: 0.545,
    zenith: new THREE.Color('#071D40'),
    midSky: new THREE.Color('#2A5D94'),
    horizon: new THREE.Color('#C8DBEB'),
    ground: new THREE.Color('#34506E'),
    fog: new THREE.Color('#7494B2'),
    fogDensity: 0.0032,
    sunDir: new THREE.Vector3(0.54, 0.64, 0.34).normalize(),
    sunColor: new THREE.Color('#FFF7EA'),
    sunIntensity: 1.76,
    skyAmbient: new THREE.Color('#8CB6E0'),
    groundAmbient: new THREE.Color('#44607E'),
    rimColor: new THREE.Color('#B5D7F8'),
    rimIntensity: 0.50,
    mistColor: new THREE.Color('#DCE8F4'),
    mistOpacity: 0.18,
    starOpacity: 0.0,
    sunGlow: 0.48,
    alpenglow: 0.20,
    cirrusOpacity: 0.26,
  },
  {
    // Ch 08 · Sol Alto Dorado-Azul (Física Acoplada + 540 Estelas de Viento)
    p: 0.63,
    zenith: new THREE.Color('#081C38'),
    midSky: new THREE.Color('#25507D'),
    horizon: new THREE.Color('#DEC29B'),
    ground: new THREE.Color('#324963'),
    fog: new THREE.Color('#6F879E'),
    fogDensity: 0.0034,
    sunDir: new THREE.Vector3(0.76, 0.40, 0.28).normalize(),
    sunColor: new THREE.Color('#FDE7C2'),
    sunIntensity: 1.70,
    skyAmbient: new THREE.Color('#84ABD4'),
    groundAmbient: new THREE.Color('#445C75'),
    rimColor: new THREE.Color('#ADCDE8'),
    rimIntensity: 0.48,
    mistColor: new THREE.Color('#E8E0D2'),
    mistOpacity: 0.20,
    starOpacity: 0.0,
    sunGlow: 0.58,
    alpenglow: 0.46,
    cirrusOpacity: 0.28,
  },
  {
    // Ch 09 · Crepúsculo Acero Científico (Hallazgo WRF 00:00 UTC)
    p: 0.71,
    zenith: new THREE.Color('#06142B'),
    midSky: new THREE.Color('#1B3C66'),
    horizon: new THREE.Color('#83A5C6'),
    ground: new THREE.Color('#253A54'),
    fog: new THREE.Color('#476482'),
    fogDensity: 0.0038,
    sunDir: new THREE.Vector3(-0.46, 0.46, -0.56).normalize(),
    sunColor: new THREE.Color('#CFE5FC'),
    sunIntensity: 1.44,
    skyAmbient: new THREE.Color('#739BC8'),
    groundAmbient: new THREE.Color('#36506E'),
    rimColor: new THREE.Color('#9AC0E8'),
    rimIntensity: 0.52,
    mistColor: new THREE.Color('#AEC7E0'),
    mistOpacity: 0.20,
    starOpacity: 0.28,
    sunGlow: 0.34,
    alpenglow: 0.14,
    cirrusOpacity: 0.20,
  },
  {
    // Ch 10 · Ocaso Carmesí-Ámbar (Simulador de Fuego +6h en Yungay)
    p: 0.795,
    zenith: new THREE.Color('#141226'),
    midSky: new THREE.Color('#5C3144'),
    horizon: new THREE.Color('#EA8A54'),
    ground: new THREE.Color('#3F2C38'),
    fog: new THREE.Color('#8C544B'),
    fogDensity: 0.0040,
    sunDir: new THREE.Vector3(-0.82, 0.19, 0.36).normalize(),
    sunColor: new THREE.Color('#FFA96B'),
    sunIntensity: 1.68,
    skyAmbient: new THREE.Color('#A67172'),
    groundAmbient: new THREE.Color('#4B3745'),
    rimColor: new THREE.Color('#D69B8C'),
    rimIntensity: 0.54,
    mistColor: new THREE.Color('#EBB99A'),
    mistOpacity: 0.24,
    starOpacity: 0.08,
    sunGlow: 0.88,
    alpenglow: 0.80,
    cirrusOpacity: 0.34,
  },
  {
    // Ch 11 · Hora Azul Táctica Dorada (Red de Despacho COER / SERNANP)
    p: 0.88,
    zenith: new THREE.Color('#051228'),
    midSky: new THREE.Color('#1B3B64'),
    horizon: new THREE.Color('#C8B08A'),
    ground: new THREE.Color('#233850'),
    fog: new THREE.Color('#485E76'),
    fogDensity: 0.0038,
    sunDir: new THREE.Vector3(0.68, 0.30, -0.44).normalize(),
    sunColor: new THREE.Color('#F7DCAB'),
    sunIntensity: 1.52,
    skyAmbient: new THREE.Color('#6F92B8'),
    groundAmbient: new THREE.Color('#344C66'),
    rimColor: new THREE.Color('#9BBCE0'),
    rimIntensity: 0.48,
    mistColor: new THREE.Color('#CEC5B4'),
    mistOpacity: 0.22,
    starOpacity: 0.22,
    sunGlow: 0.54,
    alpenglow: 0.48,
    cirrusOpacity: 0.24,
  },
  {
    // Ch 12 · Amanecer Rosado-Dorado Monumental (Horizonte Áncash + Biomas restaurados)
    p: 1.00,
    zenith: new THREE.Color('#071D42'),
    midSky: new THREE.Color('#2D5F96'),
    horizon: new THREE.Color('#F2CFAA'),
    ground: new THREE.Color('#3F5977'),
    fog: new THREE.Color('#99ACC0'),
    fogDensity: 0.0032,
    sunDir: new THREE.Vector3(0.84, 0.23, 0.36).normalize(),
    sunColor: new THREE.Color('#FFE2B3'),
    sunIntensity: 1.82,
    skyAmbient: new THREE.Color('#90BAE3'),
    groundAmbient: new THREE.Color('#4C6884'),
    rimColor: new THREE.Color('#BED9F5'),
    rimIntensity: 0.58,
    mistColor: new THREE.Color('#F8EDE0'),
    mistOpacity: 0.44,
    starOpacity: 0.0,
    sunGlow: 0.94,
    alpenglow: 0.86,
    cirrusOpacity: 0.36,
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
  uniform float uBiomeWeight;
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

    // Paleta natural por pisos altitudinales: bosques de valle → pajonal → granito → nieve y seracs
    vec3 valleyForest = srgbToLin(vec3(0.185, 0.315, 0.205)); // #2F5034 queñuales y valles verdes
    vec3 valleyMeadow = srgbToLin(vec3(0.320, 0.435, 0.255)); // #526F41 laderas fértiles del Callejón
    vec3 valleyPuna   = srgbToLin(vec3(0.475, 0.450, 0.305)); // #79734E pajonal altoandino (ichu)
    vec3 warmGranite  = srgbToLin(vec3(0.515, 0.460, 0.398)); // #837566 granito Cordillera Blanca
    vec3 cliffSlate   = srgbToLin(vec3(0.388, 0.395, 0.415)); // #63656A escarpe granítico luminoso
    vec3 paleScree    = srgbToLin(vec3(0.635, 0.585, 0.518)); // #A29584 morrena y canchal
    vec3 glacierSnow  = srgbToLin(vec3(0.965, 0.976, 0.992)); // #F6F9FD nieve polvo fresca
    vec3 seracIce     = srgbToLin(vec3(0.545, 0.785, 0.935)); // #8BC8EE hielo glaciar turquesa-azul

    float floraPatch = vnoise(vWorldPos.xz * 0.42 + vec2(3.1, -5.4));
    vec3 lushValley = mix(valleyForest, valleyMeadow, smoothstep(0.28, 0.76, floraPatch));
    float valleyVegMask = (1.0 - smoothstep(3280.0, 3850.0, vElevM)) * (1.0 - smoothstep(0.28, 0.58, detailSlope));
    float punaMask = smoothstep(3050.0, 3550.0, vElevM) * (1.0 - smoothstep(3880.0, 4250.0, vElevM)) * (1.0 - smoothstep(0.34, 0.62, detailSlope));

    float hValley = smoothstep(1300.0, 2950.0, vElevM);
    float hHighRock = smoothstep(2950.0, 4050.0, vElevM);
    vec3 rockBase = mix(valleyPuna, warmGranite, hValley);
    rockBase = mix(rockBase, mix(cliffSlate, paleScree, strata * 0.52 + rockNoise * 0.48), hHighRock);
    // Inyección orgánica de vegetación de valle y pajonal según altitud y pendiente
    rockBase = mix(rockBase, lushValley, valleyVegMask * (0.42 + 0.48 * uBiomeWeight));
    rockBase = mix(rockBase, valleyPuna, punaMask * (0.28 + 0.38 * uBiomeWeight));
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
    float fogFactor = clamp(1.0 - exp(-pow(dist * uFogDensity * (0.60 + 0.46 * heightAtten), 1.62)), 0.0, 0.92);

    vec3 aerialColor = mix(uFogColor, skyMatch, 0.80);
    vec3 finalCol = mix(lit, aerialColor, fogFactor);

    gl_FragColor = vec4(finalCol, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

// ── Shaders del Mundo Exterior Extendido (Cordillera Negra, Marañón y Cartografía Regional) ──
const OUTER_TERRAIN_VERT = /* glsl */ `
  attribute float aElevM;
  attribute float aBlockElevY;
  attribute float aInnerMix;
  attribute float aRadialT;

  uniform float uGfsMorph;

  varying vec3 vWorldPos;
  varying vec3 vNormalW;
  varying float vElevM;
  varying float vRadialT;

  void main() {
    vElevM = aElevM;
    vRadialT = aRadialT;
    vec3 pos = position;
    // El anillo interior (aInnerMix=1) sigue el morph GFS para mantener costura cero con el modelo 3 km
    if (aInnerMix > 0.001) {
      pos.y = mix(position.y, aBlockElevY, uGfsMorph * 0.54 * aInnerMix);
    }
    vec4 wp = modelMatrix * vec4(pos, 1.0);
    vWorldPos = wp.xyz;
    vNormalW = normalize(mat3(modelMatrix) * normal);
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const OUTER_TERRAIN_FRAG = /* glsl */ `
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
  uniform float uAlpenglow;
  uniform float uGfsMorph;
  uniform float uTime;

  varying vec3 vWorldPos;
  varying vec3 vNormalW;
  varying float vElevM;
  varying float vRadialT;

  ${SKY_SAMPLE_GLSL}

  vec3 srgbToLin(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
  }

  float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.5);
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

  void main() {
    vec3 N = normalize(vNormalW);
    vec3 L = normalize(uSunDir);
    float dist = length(cameraPosition - vWorldPos);
    float slope = clamp(1.0 - N.y, 0.0, 1.0);

    // Paleta rica regional: costa ocre-terracota al Oeste, Cordillera Negra pizarra-violeta,
    // valles Conchucos/Marañón verde-salvia al Este y crestas nevadas al Sur (Huayhuash)
    float nBroad = vnoise(vWorldPos.xz * 0.09);
    float nDetail = vnoise(vWorldPos.xz * 0.36);
    float westMix = smoothstep(-6.0, -34.0, vWorldPos.x);
    float eastMix = smoothstep(6.0, 34.0, vWorldPos.x);

    vec3 coastalOchre = srgbToLin(vec3(0.62, 0.44, 0.31)); // estribaciones cálidas hacia la costa
    vec3 negraViolet  = srgbToLin(vec3(0.37, 0.36, 0.45)); // Cordillera Negra roca pizarra-violeta
    vec3 eastSage     = srgbToLin(vec3(0.24, 0.38, 0.28)); // valles Conchucos y vertiente Marañón
    vec3 highlandGold = srgbToLin(vec3(0.56, 0.50, 0.36)); // altiplanicie dorada
    vec3 ridgeSlate   = srgbToLin(vec3(0.42, 0.44, 0.48));
    vec3 farSnow      = srgbToLin(vec3(0.88, 0.92, 0.96));

    vec3 baseCol = mix(highlandGold, ridgeSlate, smoothstep(2600.0, 4100.0, vElevM));
    baseCol = mix(baseCol, mix(negraViolet, coastalOchre, smoothstep(3200.0, 1400.0, vElevM)), westMix * 0.72);
    baseCol = mix(baseCol, eastSage, eastMix * (1.0 - smoothstep(3100.0, 4200.0, vElevM)) * 0.78);
    baseCol = mix(baseCol, farSnow, smoothstep(4250.0, 4950.0, vElevM) * (1.0 - smoothstep(0.32, 0.65, slope)) * 0.76);
    baseCol *= (0.88 + 0.22 * (nBroad * 0.6 + nDetail * 0.4));

    float ndl = dot(N, L);
    float sunDiff = clamp((ndl + 0.26) / 1.26, 0.0, 1.0);
    float hemiT = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 ambient = mix(uGroundAmbient, uSkyAmbient, hemiT) * 0.92;
    vec3 lit = baseCol * (ambient + uSunColor * sunDiff * uSunIntensity * 0.92);

    // Alpenglow cromático sutil en crestas periféricas
    float outerGlow = smoothstep(3200.0, 4600.0, vElevM) * smoothstep(0.0, 0.65, ndl) * uAlpenglow * 0.16;
    lit += srgbToLin(vec3(1.0, 0.78, 0.56)) * outerGlow;

    // Trazos topográficos cada 400 m + retícula regional GFS 27 km (7.38 u) con color sutil
    float radialFade = (1.0 - smoothstep(0.18, 0.88, vRadialT)) * smoothstep(0.0, 0.03, vRadialT);
    float c400 = abs(fract(vElevM / 400.0 + 0.5) - 0.5);
    float contourLine = 1.0 - smoothstep(0.0, max(fwidth(vElevM / 400.0) * 1.35, 0.018), c400);
    vec3 goldStroke = srgbToLin(vec3(0.89, 0.77, 0.54));
    lit = mix(lit, goldStroke, contourLine * 0.19 * radialFade);

    // Retícula cartográfica regional 27 km (contexto GFS alrededor del dominio 3 km)
    vec2 gfsGrid = vWorldPos.xz / (9.0 * 0.82);
    vec2 gf = abs(fract(gfsGrid - 0.5) - 0.5);
    vec2 gfw = max(fwidth(gfsGrid), vec2(0.008));
    vec2 gxy = 1.0 - smoothstep(vec2(0.0), gfw * 1.5, gf);
    float gridStroke = max(gxy.x, gxy.y);
    // Cruces luminosas en intersecciones lat/lon
    float crossNode = (1.0 - smoothstep(0.0, 0.055, length(fract(gfsGrid + 0.5) - 0.5))) * 0.65;
    vec3 cyanStroke = srgbToLin(vec3(0.56, 0.80, 0.96));
    float gridVis = mix(0.22, 0.52, uGfsMorph) * radialFade;
    lit = mix(lit, mix(cyanStroke, goldStroke, 0.45), clamp(gridStroke * gridVis + crossNode * gridVis, 0.0, 0.55));

    // Pulso de onda cartográfica sutil expandiéndose desde la cordillera
    float wave = exp(-pow(fract(vRadialT * 2.2 - uTime * 0.055) - 0.5, 2.0) * 90.0) * radialFade * 0.08;
    lit += goldStroke * wave;

    // Fusión atmosférica continua hacia el cielo (cero borde duro en horizonte)
    vec3 viewDir = normalize(vWorldPos - cameraPosition);
    vec3 skyMatch = sampleContinuousSky(
      viewDir, uZenithColor, uMidSkyColor, uHorizonColor, uGroundColor, uSunDir, uSunColor, uSunGlow
    );
    float heightAtten = exp(-max(vWorldPos.y - 2.4, 0.0) * 0.072);
    float fogFactor = 1.0 - exp(-pow(dist * uFogDensity * (0.60 + 0.46 * heightAtten), 1.62));
    float farHorizonBlend = smoothstep(0.54, 0.97, vRadialT);
    float finalFog = clamp(max(fogFactor, farHorizonBlend), 0.0, 0.995);

    vec3 aerialColor = mix(uFogColor, skyMatch, 0.86);
    vec3 finalCol = mix(lit, aerialColor, finalFog);

    gl_FragColor = vec4(finalCol, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

// ── Shaders de Vegetación Andina Instanciada (Queñuales + Pajonal Ichu) ────
const FLORA_VERTEX_SHADER = /* glsl */ `
  attribute vec3 aTint;
  attribute float aSway;

  uniform float uFloraScale;
  uniform float uTime;
  uniform float uWindAmp;

  varying vec3 vNormalW;
  varying vec3 vWorldPos;
  varying vec3 vTint;
  varying float vHeightT;

  void main() {
    vTint = aTint;
    vHeightT = clamp(position.y * 2.4, 0.0, 1.0);
    vec3 localPos = position * uFloraScale;
    float sway = sin(uTime * 1.85 + aSway) * 0.028 * uWindAmp * vHeightT * uFloraScale;
    localPos.x += sway;
    localPos.z += sway * 0.65;

    #ifdef USE_INSTANCING
      vec4 instPos = instanceMatrix * vec4(localPos, 1.0);
      vec3 instNorm = normalize(mat3(instanceMatrix) * normal);
    #else
      vec4 instPos = vec4(localPos, 1.0);
      vec3 instNorm = normal;
    #endif

    vec4 wp = modelMatrix * instPos;
    vWorldPos = wp.xyz;
    vNormalW = normalize(mat3(modelMatrix) * instNorm);
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const FLORA_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uSunDir;
  uniform vec3 uSunColor;
  uniform float uSunIntensity;
  uniform vec3 uSkyAmbient;
  uniform vec3 uGroundAmbient;
  uniform vec3 uFogColor;
  uniform float uFogDensity;
  uniform vec3 uZenithColor;
  uniform vec3 uMidSkyColor;
  uniform vec3 uHorizonColor;
  uniform vec3 uGroundColor;
  uniform float uSunGlow;

  varying vec3 vNormalW;
  varying vec3 vWorldPos;
  varying vec3 vTint;
  varying float vHeightT;

  ${SKY_SAMPLE_GLSL}

  vec3 srgbToLin(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
  }

  void main() {
    vec3 N = normalize(vNormalW);
    vec3 L = normalize(uSunDir);
    float diff = clamp((dot(N, L) + 0.30) / 1.30, 0.0, 1.0);
    float hemiT = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 ambient = mix(uGroundAmbient, uSkyAmbient, hemiT) * (0.76 + 0.28 * vHeightT);
    vec3 baseCol = srgbToLin(vTint) * (0.78 + 0.34 * vHeightT);
    vec3 lit = baseCol * (ambient + uSunColor * diff * uSunIntensity * 0.94);

    float dist = length(cameraPosition - vWorldPos);
    vec3 viewDir = normalize(vWorldPos - cameraPosition);
    vec3 skyMatch = sampleContinuousSky(
      viewDir, uZenithColor, uMidSkyColor, uHorizonColor, uGroundColor, uSunDir, uSunColor, uSunGlow
    );
    float heightAtten = exp(-max(vWorldPos.y - 2.4, 0.0) * 0.072);
    float fogFactor = clamp(1.0 - exp(-pow(dist * uFogDensity * (0.60 + 0.46 * heightAtten), 1.62)), 0.0, 0.92);
    vec3 finalCol = mix(lit, mix(uFogColor, skyMatch, 0.80), fogFactor);

    gl_FragColor = vec4(finalCol, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

// ── Shader de Lagunas Glaciares Turquesa (Llanganuco, Parón, Querococha) ──
const LAGOON_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  varying vec3 vWorldPos;
  void main() {
    vUv = uv;
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const LAGOON_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uSunColor;
  uniform vec3 uSkyAmbient;
  uniform float uOpacity;
  uniform float uTime;
  varying vec2 vUv;
  varying vec3 vWorldPos;

  void main() {
    vec2 p = (vUv - 0.5) * 2.0;
    float r = length(p);
    float mask = 1.0 - smoothstep(0.55, 1.0, r);
    if (mask < 0.01) discard;
    float ripple = 0.92 + 0.08 * sin(vWorldPos.x * 16.0 + uTime * 2.1) * cos(vWorldPos.z * 14.0 - uTime * 1.7);
    vec3 deepTurq = vec3(0.06, 0.42, 0.52);
    vec3 glacialCyan = vec3(0.24, 0.72, 0.78);
    vec3 col = mix(glacialCyan, deepTurq, smoothstep(0.0, 0.82, r)) * ripple;
    col = mix(col, uSkyAmbient * 0.95 + uSunColor * 0.15, 0.26);
    gl_FragColor = vec4(col, mask * uOpacity);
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
    this._biomeWeight = 1.0;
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

    this.camera = new THREE.PerspectiveCamera(41, w / h, 0.15, 420);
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
    this.controls.maxDistance = 120.0;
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
    this.outerTerrainMesh = null;
    this.outerTerrainMat = null;
    this.skirtMesh = null;
    this.skirtMat = null;
    this.tex3km = null;
    this.texGfs = null;

    // Contexto cartográfico regional, flora andina instanciada y lagunas glaciares
    this.cartoGroup = new THREE.Group();
    this.cartoMats = [];
    this.scene.add(this.cartoGroup);

    this.floraGroup = new THREE.Group();
    this.floraMats = [];
    this.scene.add(this.floraGroup);

    this.lagoonGroup = new THREE.Group();
    this.lagoonMats = [];
    this.scene.add(this.lagoonGroup);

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

  // ── Curvas cinematográficas de cámara (14 nodos para 12 capítulos fluidos) ──
  _buildCameraSplines() {
    this.posCurve = new THREE.CatmullRomCurve3(
      [
        new THREE.Vector3(-11.2, 13.6, 20.4),   // 00 · Ch01 Alba Hero (valles con flora + nieve Huascarán + entorno)
        new THREE.Vector3(-15.6, 12.8, 12.6),   // 01 · Ch02 Mañana Biomas (vuelo rasante valles -> cumbres)
        new THREE.Vector3(-25.8, 25.2, 10.4),   // 02 · Ch03 Pizarra GFS 27 km (bloques + grilla regional exterior)
        new THREE.Vector3(-18.2, 18.6, 17.8),   // 03 · Ch04 Noche Helada IHA (estrellado sobre puna)
        new THREE.Vector3(17.4, 15.8, 7.6),     // 04 · Ch05 Pre-Alba Falsas Alarmas (vertiente este Chacas/Chavín)
        new THREE.Vector3(-19.4, 16.8, 14.2),   // 05 · Ch06 Tarde Seca Incendios IFIA + pavesas
        new THREE.Vector3(-21.0, 17.6, 5.4),    // 06 · Ch07 Mediodía Red FiLM 3 km (switch en vivo)
        new THREE.Vector3(-13.4, 14.8, -0.8),   // 07 · Ch08 Sol Alto Física y Viento (Llanganuco + 540 estelas)
        new THREE.Vector3(-24.0, 22.4, -8.8),   // 08 · Ch09 Crepúsculo 00 UTC (vista sinóptica 70×35)
        new THREE.Vector3(-14.6, 14.2, -5.2),   // 09 · Ch10 Ocaso Carmesí Simulador Yungay +6 h
        new THREE.Vector3(-11.8, 14.0, 18.2),   // 10 · Ch11 Hora Azul Red COER (Huaraz + balizas + arcos)
        new THREE.Vector3(-18.8, 18.4, 2.2),    // 11 · Transición orbital hacia cara norte del Huascarán
        new THREE.Vector3(-18.0, 18.8, -11.4),  // 12 · Paso junto a glaciares Huascarán y Alpamayo
        new THREE.Vector3(-12.6, 18.2, -23.2),  // 13 · Ch12 Amanecer Rosado-Dorado Horizonte Áncash
      ],
      false,
      'centripetal',
      0.5
    );

    this.targetCurve = new THREE.CatmullRomCurve3(
      [
        new THREE.Vector3(0.4, 8.6, -5.4),      // 00 · Cresta Huascarán + valles Callejón
        new THREE.Vector3(-1.4, 7.4, -2.4),     // 01 · Transición queñuales -> glaciares
        new THREE.Vector3(0.8, 5.8, -1.0),      // 02 · Macro-bloques GFS 27 km
        new THREE.Vector3(1.8, 6.8, 4.2),       // 03 · Puna y quebradas heladas
        new THREE.Vector3(3.4, 6.6, -2.8),      // 04 · Chacas y valles Conchucos
        new THREE.Vector3(0.6, 7.0, 2.6),       // 05 · Laderas secas e incendios IFIA
        new THREE.Vector3(-0.3, 7.6, -4.2),     // 06 · Eje Llanganuco-Huascarán
        new THREE.Vector3(0.5, 7.9, -6.2),      // 07 · Corredor de viento Llanganuco
        new THREE.Vector3(0.2, 6.8, -1.6),      // 08 · Dominio completo 70×35
        new THREE.Vector3(-1.4, 7.4, -7.2),     // 09 · Foco Yungay / Llanganuco
        new THREE.Vector3(2.2, 7.0, 5.0),       // 10 · Huaraz COER y Quilcayhuanca
        new THREE.Vector3(0.0, 8.2, -4.8),      // 11 · Macizo central
        new THREE.Vector3(-0.6, 8.8, -6.4),     // 12 · Glaciar Huascarán
        new THREE.Vector3(-0.7, 9.0, -6.8),     // 13 · Amanecer Alpamayo-Huascarán
      ],
      false,
      'centripetal',
      0.5
    );
  }

  _buildSkyDome() {
    const geo = new THREE.SphereGeometry(340, 40, 28);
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
    this._buildAndeanFlora();
    this._buildGlacierAccents();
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
        uBiomeWeight: { value: 1.0 },
        uAlpenglow: { value: 0.76 },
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

    this._buildOuterCordilleraWorld(positions, blockElevYAttr);
    this._buildCartographicContext(positions);
  }

  // ── Extensión Topográfica Exterior Continua (cosida al perímetro 70×35 sin saltos) ──
  _buildOuterCordilleraWorld(terrainPos, blockElevYAttr) {
    this._disposeMesh(this.outerTerrainMesh);

    const hiRows = this.hiRows;
    const hiCols = this.hiCols;
    const hx = (this.cols - 1) * 0.5 * SCALE_X;
    const hz = (this.rows - 1) * 0.5 * SCALE_Z;

    // Recorre el perímetro exacto del modelo principal en sentido antihorario (paso=2 para fluidez GPU)
    const borderSamples = [];
    const pushBorder = (hr, hc) => {
      const vi = hr * hiCols + hc;
      borderSamples.push({
        x: terrainPos[vi * 3],
        y: terrainPos[vi * 3 + 1],
        z: terrainPos[vi * 3 + 2],
        blockY: blockElevYAttr[vi],
        elevM: terrainPos[vi * 3 + 1] / ELEV_SCALE,
      });
    };

    const step = 2;
    // Borde Sur (hr = 0, hc: 0 -> hiCols-1)
    for (let hc = 0; hc < hiCols - 1; hc += step) pushBorder(0, hc);
    // Borde Este (hc = hiCols-1, hr: 0 -> hiRows-1)
    for (let hr = 0; hr < hiRows - 1; hr += step) pushBorder(hr, hiCols - 1);
    // Borde Norte (hr = hiRows-1, hc: hiCols-1 -> 0)
    for (let hc = hiCols - 1; hc > 0; hc -= step) pushBorder(hiRows - 1, hc);
    // Borde Oeste (hc = 0, hr: hiRows-1 -> 0)
    for (let hr = hiRows - 1; hr > 0; hr -= step) pushBorder(hr, 0);

    const P = borderSamples.length;
    const RINGS = 26;
    const MAX_DIST = 98.0;
    const totalVerts = (RINGS + 1) * P;

    const posArr = new Float32Array(totalVerts * 3);
    const elevArr = new Float32Array(totalVerts);
    const blockArr = new Float32Array(totalVerts);
    const innerMixArr = new Float32Array(totalVerts);
    const radialArr = new Float32Array(totalVerts);

    for (let k = 0; k <= RINGS; k++) {
      const t = k / RINGS;
      const dist = Math.pow(t, 1.68) * MAX_DIST;
      const sx = 1.0 + dist / hx;
      const sz = 1.0 + dist / hz;
      const blendOut = smoothstep(0.0, 0.24, t);
      const horizonDrop = 1.0 - smoothstep(0.58, 1.0, t) * 0.72;
      const innerMix = 1.0 - smoothstep(0.0, 0.14, t);

      for (let i = 0; i < P; i++) {
        const b = borderSamples[i];
        const wx = b.x * sx;
        const wz = b.z * sz;

        // Relieve regional natural: Cordillera Negra (Oeste), Conchucos/Marañón (Este), Huayhuash (Sur)
        const nMacro = ridgedAreteFbm(wx * 0.048 + 4.2, wz * 0.048 - 2.7, 4);
        const nFine = ridgedAreteFbm(wx * 0.125 - 7.1, wz * 0.125 + 6.3, 3);
        const westCoastDrop = smoothstep(-28.0, -90.0, wx);
        const cordilleraNegra = Math.exp(-Math.pow((wx + 24.0) / 14.0, 2)) * 1380.0;
        const easternSpurs = Math.exp(-Math.pow((wx - 26.0) / 18.0, 2)) * 1050.0;
        const southHuayhuash = Math.exp(-Math.pow((wz - 42.0) / 20.0, 2)) * 1450.0;

        const synthBaseM = (
          2450.0
          + cordilleraNegra
          + easternSpurs
          + southHuayhuash
          - westCoastDrop * 1650.0
          + nMacro * 1280.0
          + nFine * 420.0
        ) * horizonDrop;

        const elevM = Math.max(120.0, lerp(b.elevM, synthBaseM, blendOut));
        const wy = k === 0 ? b.y : elevM * ELEV_SCALE;

        const vi = k * P + i;
        posArr[vi * 3] = wx;
        posArr[vi * 3 + 1] = wy;
        posArr[vi * 3 + 2] = wz;
        elevArr[vi] = elevM;
        blockArr[vi] = k === 0 ? b.blockY : wy;
        innerMixArr[vi] = innerMix;
        radialArr[vi] = t;
      }
    }

    const indices = new Uint32Array(RINGS * P * 6);
    let ptr = 0;
    for (let k = 0; k < RINGS; k++) {
      for (let i = 0; i < P; i++) {
        const nextI = (i + 1) % P;
        const a = k * P + i;
        const b = k * P + nextI;
        const c = (k + 1) * P + i;
        const d = (k + 1) * P + nextI;
        indices[ptr++] = a;
        indices[ptr++] = c;
        indices[ptr++] = b;
        indices[ptr++] = b;
        indices[ptr++] = c;
        indices[ptr++] = d;
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
    geo.setAttribute('aElevM', new THREE.BufferAttribute(elevArr, 1));
    geo.setAttribute('aBlockElevY', new THREE.BufferAttribute(blockArr, 1));
    geo.setAttribute('aInnerMix', new THREE.BufferAttribute(innerMixArr, 1));
    geo.setAttribute('aRadialT', new THREE.BufferAttribute(radialArr, 1));
    geo.setIndex(new THREE.BufferAttribute(indices, 1));
    geo.computeVertexNormals();

    this.outerTerrainMat = new THREE.ShaderMaterial({
      uniforms: {
        uSunDir: { value: new THREE.Vector3(0.84, 0.26, -0.34).normalize() },
        uSunColor: { value: new THREE.Color('#FFE8BE') },
        uSunIntensity: { value: 1.76 },
        uSkyAmbient: { value: new THREE.Color('#8FB8E3') },
        uGroundAmbient: { value: new THREE.Color('#4B6784') },
        uRimColor: { value: new THREE.Color('#B4D4F5') },
        uRimIntensity: { value: 0.58 },
        uFogColor: { value: new THREE.Color('#95ACC2') },
        uFogDensity: { value: 0.0033 },
        uZenithColor: { value: new THREE.Color('#071D42') },
        uMidSkyColor: { value: new THREE.Color('#2B5D96') },
        uHorizonColor: { value: new THREE.Color('#EBD2A4') },
        uGroundColor: { value: new THREE.Color('#3D5B78') },
        uSunGlow: { value: 0.90 },
        uAlpenglow: { value: 0.76 },
        uGfsMorph: { value: 0.0 },
        uTime: { value: 0.0 },
      },
      vertexShader: OUTER_TERRAIN_VERT,
      fragmentShader: OUTER_TERRAIN_FRAG,
      side: THREE.DoubleSide,
    });

    this.outerTerrainMesh = new THREE.Mesh(geo, this.outerTerrainMat);
    this.scene.add(this.outerTerrainMesh);
  }

  // ── Trazos Cartográficos Regionales y Marco Dorado del Dominio 3 km ──
  _buildCartographicContext(terrainPos) {
    this._clearGroup(this.cartoGroup);
    this.cartoMats.length = 0;

    const hiRows = this.hiRows;
    const hiCols = this.hiCols;
    const borderPts = [];
    const pushPt = (hr, hc) => {
      const vi = hr * hiCols + hc;
      borderPts.push(new THREE.Vector3(terrainPos[vi * 3], terrainPos[vi * 3 + 1] + 0.12, terrainPos[vi * 3 + 2]));
    };
    for (let hc = 0; hc < hiCols; hc += 2) pushPt(0, hc);
    for (let hr = 0; hr < hiRows; hr += 2) pushPt(hr, hiCols - 1);
    for (let hc = hiCols - 1; hc >= 0; hc -= 2) pushPt(hiRows - 1, hc);
    for (let hr = hiRows - 1; hr >= 0; hr -= 2) pushPt(hr, 0);

    const frameGeo = new THREE.BufferGeometry().setFromPoints(borderPts);
    const frameMat = new THREE.LineBasicMaterial({
      color: 0xe6c88a,
      transparent: true,
      opacity: 0.52,
      depthWrite: false,
    });
    this.cartoMats.push(frameMat);
    const frameLoop = new THREE.LineLoop(frameGeo, frameMat);
    frameLoop.renderOrder = 3;
    this.cartoGroup.add(frameLoop);

    // 4 escuadras arquitectónicas extendidas en las esquinas del dominio 3 km
    const hx = (this.cols - 1) * 0.5 * SCALE_X;
    const hz = (this.rows - 1) * 0.5 * SCALE_Z;
    const tickVerts = [];
    const corners = [
      { x: -hx, z: hz, dx: -1, dz: 1, hr: 0, hc: 0 },
      { x: hx, z: hz, dx: 1, dz: 1, hr: 0, hc: hiCols - 1 },
      { x: hx, z: -hz, dx: 1, dz: -1, hr: hiRows - 1, hc: hiCols - 1 },
      { x: -hx, z: -hz, dx: -1, dz: -1, hr: hiRows - 1, hc: 0 },
    ];
    for (const c of corners) {
      const vi = c.hr * hiCols + c.hc;
      const y = terrainPos[vi * 3 + 1] + 0.16;
      tickVerts.push(c.x, y, c.z, c.x + c.dx * 3.8, y, c.z);
      tickVerts.push(c.x, y, c.z, c.x, y, c.z + c.dz * 3.8);
      tickVerts.push(c.x, y, c.z, c.x, y + 1.8, c.z);
    }
    const tickGeo = new THREE.BufferGeometry();
    tickGeo.setAttribute('position', new THREE.Float32BufferAttribute(tickVerts, 3));
    const tickMat = new THREE.LineBasicMaterial({
      color: 0x8ec8f2,
      transparent: true,
      opacity: 0.48,
      depthWrite: false,
    });
    this.cartoMats.push(tickMat);
    const ticks = new THREE.LineSegments(tickGeo, tickMat);
    ticks.renderOrder = 3;
    this.cartoGroup.add(ticks);

    // Dos anillos orbitales sutiles de altimetría regional rodeando la cordillera en el horizonte
    const makeRing = (rx, rz, y, colorHex, opacity) => {
      const segs = 96;
      const pts = [];
      for (let i = 0; i <= segs; i++) {
        const a = (i / segs) * Math.PI * 2;
        pts.push(new THREE.Vector3(Math.cos(a) * rx, y, Math.sin(a) * rz));
      }
      const g = new THREE.BufferGeometry().setFromPoints(pts);
      const m = new THREE.LineBasicMaterial({
        color: colorHex,
        transparent: true,
        opacity,
        depthWrite: false,
      });
      this.cartoMats.push(m);
      const ln = new THREE.Line(g, m);
      ln.renderOrder = 1;
      this.cartoGroup.add(ln);
    };
    makeRing(38, 48, 4.4, 0xd9ba82, 0.20);
    makeRing(58, 68, 5.8, 0x7cb5e0, 0.15);
  }

  // ── Geometrías ligeras para Flora Andina (Queñual + Pajonal Ichu) ──
  _createQuenualGeometry() {
    // Árbol andino de 2 copas orgánicas + tronco en una sola geometría (~36 triángulos)
    const parts = [];
    const addCone = (rBot, rTop, h, yOff, segs, twist = 0) => {
      const g = new THREE.CylinderGeometry(rTop, rBot, h, segs, 1, false);
      g.rotateY(twist);
      g.translate(0, yOff + h * 0.5, 0);
      parts.push(g.toNonIndexed());
      g.dispose();
    };
    addCone(0.032, 0.018, 0.14, 0.0, 5, 0);
    addCone(0.155, 0.045, 0.24, 0.11, 6, 0.2);
    addCone(0.115, 0.008, 0.22, 0.27, 6, 0.7);

    const totalVerts = parts.reduce((acc, g) => acc + g.attributes.position.count, 0);
    const pos = new Float32Array(totalVerts * 3);
    const norm = new Float32Array(totalVerts * 3);
    let offset = 0;
    for (const g of parts) {
      g.computeVertexNormals();
      pos.set(g.attributes.position.array, offset * 3);
      norm.set(g.attributes.normal.array, offset * 3);
      offset += g.attributes.position.count;
      g.dispose();
    }
    const merged = new THREE.BufferGeometry();
    merged.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    merged.setAttribute('normal', new THREE.BufferAttribute(norm, 3));
    return merged;
  }

  _createIchuGeometry() {
    // Mata baja de pajonal / ichu altoandino
    const g = new THREE.DodecahedronGeometry(0.11, 0);
    g.scale(1.25, 0.72, 1.25);
    g.translate(0, 0.055, 0);
    const out = g.index ? g.toNonIndexed() : g;
    out.computeVertexNormals();
    if (out !== g) g.dispose();
    return out;
  }

  // ── Biomas 3D por Ubicación: Plantas en valles (< 3,980 m) y Cero plantas sobre nieve ──
  _buildAndeanFlora() {
    this._clearGroup(this.floraGroup);
    this.floraMats.length = 0;
    if (!this.hiDem) return;

    const treeTransforms = [];
    const ichuTransforms = [];
    const maxTrees = 740;
    const maxIchu = 520;

    const stepR = 0.65;
    const stepC = 0.65;
    let seedIdx = 0;

    for (let r = 1.5; r < this.rows - 2.5; r += stepR) {
      for (let c = 1.5; c < this.cols - 2.5; c += stepC) {
        seedIdx++;
        const jr = r + (hash2D(seedIdx, 19) - 0.5) * 0.58;
        const jc = c + (hash2D(seedIdx, 43) - 0.5) * 0.58;
        const elev = this._sampleHiDemElev(jr, jc);

        // Sin vegetación sobre la cota nival/glaciar
        if (elev < 1150 || elev > 3980) continue;

        // Pendiente local en metros/celda
        const eR = this._sampleHiDemElev(Math.min(this.rows - 1, jr + 0.5), jc);
        const eC = this._sampleHiDemElev(jr, Math.min(this.cols - 1, jc + 0.5));
        const slope = Math.hypot(eR - elev, eC - elev) / 1500.0;

        // Agrupación natural por rodales en quebradas y Callejón de Huaylas
        const groveNoise = valueNoise2D(jc * 0.36 + 2.1, jr * 0.36 - 4.7);
        const chance = hash2D(seedIdx, 97);

        if (elev <= 3620 && slope < 0.40 && groveNoise > 0.34 && chance > 0.38 && treeTransforms.length < maxTrees) {
          treeTransforms.push({
            x: this._gridToWorldX(jc),
            y: elev * ELEV_SCALE - 0.02,
            z: this._gridToWorldZ(jr),
            scale: lerp(0.85, 1.55, hash2D(seedIdx, 131)),
            rotY: hash2D(seedIdx, 173) * Math.PI * 2,
            tintPick: hash2D(seedIdx, 227),
            sway: hash2D(seedIdx, 281) * Math.PI * 2,
          });
        } else if (elev >= 3250 && elev <= 3980 && slope < 0.44 && groveNoise > 0.30 && chance > 0.46 && ichuTransforms.length < maxIchu) {
          ichuTransforms.push({
            x: this._gridToWorldX(jc),
            y: elev * ELEV_SCALE - 0.01,
            z: this._gridToWorldZ(jr),
            scale: lerp(0.75, 1.40, hash2D(seedIdx, 311)),
            rotY: hash2D(seedIdx, 349) * Math.PI * 2,
            tintPick: hash2D(seedIdx, 389),
            sway: hash2D(seedIdx, 419) * Math.PI * 2,
          });
        }
      }
    }

    const createFloraMesh = (baseGeo, items, palette) => {
      if (!items.length) {
        baseGeo.dispose();
        return;
      }
      const n = items.length;
      const tints = new Float32Array(n * 3);
      const sways = new Float32Array(n);
      const mat4 = new THREE.Matrix4();
      const quat = new THREE.Quaternion();
      const posV = new THREE.Vector3();
      const scaleV = new THREE.Vector3();
      const euler = new THREE.Euler();

      baseGeo.setAttribute('aTint', new THREE.InstancedBufferAttribute(tints, 3));
      baseGeo.setAttribute('aSway', new THREE.InstancedBufferAttribute(sways, 1));

      const mat = new THREE.ShaderMaterial({
        uniforms: {
          uFloraScale: { value: 1.0 },
          uTime: { value: 0.0 },
          uWindAmp: { value: 0.35 },
          uSunDir: { value: new THREE.Vector3(0.84, 0.26, -0.34).normalize() },
          uSunColor: { value: new THREE.Color('#FFE8BE') },
          uSunIntensity: { value: 1.76 },
          uSkyAmbient: { value: new THREE.Color('#8FB8E3') },
          uGroundAmbient: { value: new THREE.Color('#4B6784') },
          uFogColor: { value: new THREE.Color('#95ACC2') },
          uFogDensity: { value: 0.0033 },
          uZenithColor: { value: new THREE.Color('#071D42') },
          uMidSkyColor: { value: new THREE.Color('#2B5D96') },
          uHorizonColor: { value: new THREE.Color('#EBD2A4') },
          uGroundColor: { value: new THREE.Color('#3D5B78') },
          uSunGlow: { value: 0.90 },
        },
        vertexShader: FLORA_VERTEX_SHADER,
        fragmentShader: FLORA_FRAGMENT_SHADER,
      });
      this.floraMats.push(mat);

      const instMesh = new THREE.InstancedMesh(baseGeo, mat, n);
      for (let i = 0; i < n; i++) {
        const it = items[i];
        posV.set(it.x, it.y, it.z);
        euler.set(0, it.rotY, 0);
        quat.setFromEuler(euler);
        scaleV.setScalar(it.scale);
        mat4.compose(posV, quat, scaleV);
        instMesh.setMatrixAt(i, mat4);

        const palCol = palette[Math.min(palette.length - 1, Math.floor(it.tintPick * palette.length))];
        tints[i * 3] = palCol[0];
        tints[i * 3 + 1] = palCol[1];
        tints[i * 3 + 2] = palCol[2];
        sways[i] = it.sway;
      }
      instMesh.instanceMatrix.needsUpdate = true;
      instMesh.frustumCulled = false;
      this.floraGroup.add(instMesh);
    };

    // Queñuales y bosques de valle (oliva profundo, pino andino, eucalipto, salvia)
    createFloraMesh(this._createQuenualGeometry(), treeTransforms, [
      [0.16, 0.30, 0.19],
      [0.22, 0.38, 0.23],
      [0.29, 0.45, 0.27],
      [0.36, 0.49, 0.27],
    ]);

    // Pajonal / ichu altoandino (dorado-oliva y verde puna)
    createFloraMesh(this._createIchuGeometry(), ichuTransforms, [
      [0.52, 0.51, 0.28],
      [0.44, 0.48, 0.26],
      [0.58, 0.53, 0.31],
      [0.37, 0.44, 0.25],
    ]);
  }

  // ── Lagunas Glaciares Turquesa en Alta Montaña (Llanganuco, Parón, Querococha) ──
  _buildGlacierAccents() {
    this._clearGroup(this.lagoonGroup);
    this.lagoonMats.length = 0;
    if (!this.hiDem) return;

    const lagoons = [
      { r: 44.0, c: 13.8, rx: 1.05, rz: 0.52, rot: -0.35 }, // Llanganuco
      { r: 47.4, c: 12.6, rx: 1.15, rz: 0.48, rot: -0.22 }, // Laguna Parón
      { r: 17.4, c: 22.8, rx: 0.96, rz: 0.58, rot: 0.40 },  // Querococha
      { r: 30.2, c: 22.4, rx: 0.78, rz: 0.42, rot: 0.18 },  // Palcacocha / Quilcayhuanca
    ];

    for (const lg of lagoons) {
      const elev = this._sampleHiDemElev(lg.r, lg.c);
      const geo = new THREE.PlaneGeometry(lg.rx * 2, lg.rz * 2, 1, 1);
      geo.rotateX(-Math.PI * 0.5);
      const mat = new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        uniforms: {
          uSunColor: { value: new THREE.Color('#FFE8BE') },
          uSkyAmbient: { value: new THREE.Color('#8FB8E3') },
          uOpacity: { value: 0.88 },
          uTime: { value: 0.0 },
        },
        vertexShader: LAGOON_VERTEX_SHADER,
        fragmentShader: LAGOON_FRAGMENT_SHADER,
      });
      this.lagoonMats.push(mat);
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(this._gridToWorldX(lg.c), elev * ELEV_SCALE + 0.08, this._gridToWorldZ(lg.r));
      mesh.rotation.y = lg.rot;
      mesh.renderOrder = 2;
      this.lagoonGroup.add(mesh);
    }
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
    const panelActiveDesktop = this.panelOpen && !this.freeFlight && w >= 900 && p >= 0.068;
    const panelActiveMobile = this.panelOpen && !this.freeFlight && w < 900 && p >= 0.068;
    const heroActive = p < 0.075 && !this.freeFlight;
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
      if (stage === 4 && (it.id === 'chacas' || it.id === 'caraz')) prio += 30;
      if ((stage === 6 || stage === 7 || stage === 9) && it.kind === 'pnh') prio += 22;
      if (stage === 10 && (it.id === 'huaraz' || it.id === 'pnh_quilcayhuanca')) prio += 28;
      if ((stage === 0 || stage === 1 || stage === 11) && (it.id === 'huascaran' || it.id === 'alpamayo')) prio += 20;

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
    return 11;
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

    // Morph continuo a lo largo de los 12 capítulos:
    // Ch01 [0.00–0.08] Alba Hero + Biomas 100% | Ch02 [0.08–0.16] Mañana Biomas (flora/nieve)
    // Ch03 [0.16–0.25] Pizarra GFS 27 km | Ch04 [0.25–0.33] Medianoche Helada IHA
    // Ch05 [0.33–0.42] Pre-Alba Falsas Alarmas | Ch06 [0.42–0.50] Tarde Seca Incendios IFIA
    // Ch07 [0.50–0.59] Mediodía Red FiLM 3 km (Switch) | Ch08 [0.59–0.67] Sol Alto Física + Viento
    // Ch09 [0.67–0.75] Crepúsculo 00 UTC | Ch10 [0.75–0.84] Ocaso Simulador Yungay +6h
    // Ch11 [0.84–0.92] Hora Azul Red COER | Ch12 [0.92–1.00] Amanecer Horizonte + Biomas 100%
    let targetGfs = smoothstep(0.145, 0.19, p) * (1.0 - smoothstep(0.23, 0.27, p));
    let targetFrost = smoothstep(0.235, 0.275, p) * (1.0 - smoothstep(0.39, 0.435, p)) * 0.95;
    let targetFire = Math.max(
      smoothstep(0.405, 0.445, p) * (1.0 - smoothstep(0.485, 0.525, p)) * 0.96,
      smoothstep(0.735, 0.775, p) * (1.0 - smoothstep(0.825, 0.86, p)) * 0.86
    );
    let targetDual = smoothstep(0.485, 0.53, p) * (1.0 - smoothstep(0.65, 0.695, p)) * 0.94;
    let targetTac = Math.max(
      smoothstep(0.655, 0.695, p) * (1.0 - smoothstep(0.745, 0.78, p)) * 0.90,
      smoothstep(0.825, 0.86, p) * (1.0 - smoothstep(0.905, 0.94, p)) * 0.88
    );
    let targetContour = Math.max(
      smoothstep(0.33, 0.37, p) * (1.0 - smoothstep(0.40, 0.44, p)) * 0.55,
      smoothstep(0.575, 0.615, p) * (1.0 - smoothstep(0.905, 0.945, p)) * 0.92
    );
    let targetCoer = smoothstep(0.825, 0.865, p) * (1.0 - smoothstep(0.905, 0.945, p));
    let targetEmber = Math.max(
      smoothstep(0.41, 0.45, p) * (1.0 - smoothstep(0.495, 0.53, p)) * 0.94,
      smoothstep(0.58, 0.615, p) * (1.0 - smoothstep(0.66, 0.695, p)) * 0.52,
      smoothstep(0.74, 0.78, p) * (1.0 - smoothstep(0.83, 0.865, p)) * 0.96
    );
    // Biomas (plantas/queñuales + lagunas turquesa) al 100% en Ch 01, 02 y 12; se atenúan en mapas térmicos/GFS
    let targetBiome = Math.max(
      1.0 - smoothstep(0.14, 0.20, p),
      smoothstep(0.905, 0.955, p)
    );

    let targetWindOp = 0.24;
    let targetWindGfs = 0.0;
    let targetWindAudio = 0.28;

    if (p < 0.16) {
      targetWindOp = 0.22;
      targetWindAudio = 0.28;
    } else if (p < 0.25) {
      targetWindOp = 0.16;
      targetWindGfs = 1.0;
      targetWindAudio = 0.18;
    } else if (p < 0.42) {
      targetWindOp = 0.34;
      targetWindAudio = 0.36;
    } else if (p < 0.50) {
      targetWindOp = 0.70;
      targetWindAudio = 0.76;
    } else if (p < 0.67) {
      targetWindOp = 0.90;
      targetWindAudio = 0.90;
    } else if (p < 0.75) {
      targetWindOp = 0.44;
      targetWindAudio = 0.48;
    } else if (p < 0.84) {
      targetWindOp = 0.84;
      targetWindAudio = 0.86;
    } else if (p < 0.92) {
      targetWindOp = 0.38;
      targetWindAudio = 0.54;
    } else {
      targetWindOp = 0.30;
      targetWindAudio = 0.42;
    }

    const inDataChapters = p >= 0.15 && p <= 0.93;
    if (this.resolutionOverride === 'gfs27') {
      targetGfs = 1.0;
      targetDual = 0.0;
      targetFrost = 0.0;
      targetFire = 0.0;
      targetTac = 0.0;
      targetContour = 0.0;
      targetEmber = 0.0;
      targetBiome = 0.0;
      targetWindOp = 0.24;
      targetWindGfs = 1.0;
      targetWindAudio = 0.20;
    } else if (this.resolutionOverride === 'model3' && inDataChapters) {
      targetGfs = 0.0;
      if (this.activeStageIdx === 2 || this.activeStageIdx === 6 || this.activeStageIdx === 7) {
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
    this._biomeWeight = THREE.MathUtils.damp(this._biomeWeight, targetBiome, dampLambda, stepDt);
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
      u.uBiomeWeight.value = this._biomeWeight;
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

    if (this.outerTerrainMat) {
      const ou = this.outerTerrainMat.uniforms;
      ou.uGfsMorph.value = this._gfsMorph;
      ou.uTime.value = animT;
      ou.uAlpenglow.value = atmo.alpenglow;
      ou.uSunDir.value.copy(atmo.sunDir);
      ou.uSunColor.value.copy(atmo.sunColor);
      ou.uSunIntensity.value = atmo.sunIntensity;
      ou.uSkyAmbient.value.copy(atmo.skyAmbient);
      ou.uGroundAmbient.value.copy(atmo.groundAmbient);
      ou.uRimColor.value.copy(atmo.rimColor);
      ou.uRimIntensity.value = atmo.rimIntensity;
      ou.uFogColor.value.copy(atmo.fog);
      ou.uFogDensity.value = atmo.fogDensity;
      ou.uZenithColor.value.copy(atmo.zenith);
      ou.uMidSkyColor.value.copy(atmo.midSky);
      ou.uHorizonColor.value.copy(atmo.horizon);
      ou.uGroundColor.value.copy(atmo.ground);
      ou.uSunGlow.value = atmo.sunGlow;
    }

    // Flora andina 3D: visible en capítulos naturales (01, 02, 12), se retrae limpiamente en GFS/mapas térmicos
    const floraScale = clamp01(this._biomeWeight * (1.0 - this._gfsMorph * 0.95));
    const showFlora = floraScale > 0.03;
    this.floraGroup.visible = showFlora;
    if (showFlora) {
      for (let i = 0; i < this.floraMats.length; i++) {
        const fu = this.floraMats[i].uniforms;
        fu.uFloraScale.value = floraScale;
        fu.uTime.value = animT;
        fu.uWindAmp.value = 0.4 + this._windIntensity01 * 1.1;
        fu.uSunDir.value.copy(atmo.sunDir);
        fu.uSunColor.value.copy(atmo.sunColor);
        fu.uSunIntensity.value = atmo.sunIntensity;
        fu.uSkyAmbient.value.copy(atmo.skyAmbient);
        fu.uGroundAmbient.value.copy(atmo.groundAmbient);
        fu.uFogColor.value.copy(atmo.fog);
        fu.uFogDensity.value = atmo.fogDensity;
        fu.uZenithColor.value.copy(atmo.zenith);
        fu.uMidSkyColor.value.copy(atmo.midSky);
        fu.uHorizonColor.value.copy(atmo.horizon);
        fu.uGroundColor.value.copy(atmo.ground);
        fu.uSunGlow.value = atmo.sunGlow;
      }
    }

    // Lagunas glaciares turquesa
    const lagoonOp = clamp01((0.32 + 0.60 * this._biomeWeight) * (1.0 - this._gfsMorph));
    this.lagoonGroup.visible = lagoonOp > 0.04;
    if (this.lagoonGroup.visible) {
      for (let i = 0; i < this.lagoonMats.length; i++) {
        const lu = this.lagoonMats[i].uniforms;
        lu.uSunColor.value.copy(atmo.sunColor);
        lu.uSkyAmbient.value.copy(atmo.skyAmbient);
        lu.uOpacity.value = lagoonOp;
        lu.uTime.value = animT;
      }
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
        const heroWeight = 1.0 - smoothstep(0.04, 0.08, p);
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

    this.camera.position.x = clamp(this.camera.position.x, -68, 68);
    this.camera.position.z = clamp(this.camera.position.z, -76, 76);
    const floorY = this._sampleWorldTerrainY(this.camera.position.x, this.camera.position.z) + 1.35;
    this.camera.position.y = clamp(this.camera.position.y, floorY, 56);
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

    const wantOffset = !this.freeFlight && this._width >= 900 && (this.panelOpen || this.currentProgress < 0.075);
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
    this.floraMats.length = 0;
    this.cartoMats.length = 0;
    this.lagoonMats.length = 0;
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
