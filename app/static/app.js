/**
 * KallpaCOER 3D — Centro de Mando Ejecutivo 3D (Three.js offline)
 *
 * - Relieve SRTM bicúbico 140×70 con shader alpino + curvas topográficas 500 m
 * - Simulador interactivo de propagación de incendio (+1h / +3h / +6h) con arco COER 3D
 * - Umbrales operativos dinámicos (Helada °C / Viento m/s) resaltados en vivo en 3D
 * - Alerta comunitaria bilingüe Español + Quechua Ancashino + Audio Web Speech
 * - Comparador contrafactual 3 km vs GFS 27 km + Copiloto + Exportación TXT / CSV / GeoJSON
 */

import * as THREE from 'three';
import { OrbitControls } from '/static/vendor/OrbitControls.js';
import Lenis from 'lenis';

const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const LENIS_EASE = (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t));
let lenis = null;
let lastScrollProgress = -1;

const THEME_STORAGE_KEY = 'kallpacoer-theme';

function getInitialTheme() {
  try {
    return localStorage.getItem(THEME_STORAGE_KEY) === 'dark' ? 'dark' : 'light';
  } catch {
    return 'light';
  }
}

const STATE = {
  theme: getInitialTheme(),
  mode: 'historical',
  hours: 48,
  startDate: '2024-06-24',
  endDate: '2024-06-25',
  payload: null,
  hourIdx: 0,
  layer: 'dual',          // dual | fire | frost | t_c | wind | rh
  source: 'model',        // model | gfs | delta
  filter: 'all',          // all | fire | frost | false_alarm
  searchQuery: '',
  activeTab: 'sectors',   // sectors | simulator | contrast | assistant
  selectedZoneId: null,
  showWind: true,
  showPins: true,
  playing: false,
  playTimer: null,
  simPickingMode: false,
  simulation: null,
  threshHighlight: false,
  frostThreshC: 0.5,
  windThreshMs: 8.0,
};

// ── Utilidades matemáticas y paletas científicas (alto contraste sobre obsidiana) ──
function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function smoothstep(e0, e1, x) {
  const t = clamp01((x - e0) / (e1 - e0));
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
    const val = catmullRom1D(
      row[clamp(c0 - 1, 0, cols - 1)],
      row[clamp(c0, 0, cols - 1)],
      row[clamp(c0 + 1, 0, cols - 1)],
      row[clamp(c0 + 2, 0, cols - 1)],
      fc
    );
    if (j === -1) v0 = val;
    else if (j === 0) v1 = val;
    else if (j === 1) v2 = val;
    else v3 = val;
  }
  return catmullRom1D(v0, v1, v2, v3, fr);
}

function hash2D(ix, iy) {
  let n = Math.imul(ix, 374761393) + Math.imul(iy, 668265263);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

function vnoise2D(x, y) {
  const ix = Math.floor(x), iy = Math.floor(y);
  const fx = x - ix, fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  return lerp(
    lerp(hash2D(ix, iy), hash2D(ix + 1, iy), ux),
    lerp(hash2D(ix, iy + 1), hash2D(ix + 1, iy + 1), ux),
    uy
  );
}

function ridgeMicro(x, y) {
  let sum = 0, amp = 0.55, px = x, py = y;
  for (let i = 0; i < 3; i++) {
    const n = vnoise2D(px + 13.1 * i, py - 9.7 * i);
    const r = 1.0 - Math.abs(n * 2.0 - 1.0);
    sum += r * r * amp;
    const nx = (px * 0.8 - py * 0.6) * 2.05;
    const ny = (px * 0.6 + py * 0.8) * 2.05;
    px = nx; py = ny;
    amp *= 0.48;
  }
  return clamp((sum - 0.36) * 2.0, -1, 1);
}

function sampleRamp(stops, t) {
  const x = clamp01(t);
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (x >= t0 && x <= t1) {
      const f = (x - t0) / Math.max(1e-6, t1 - t0);
      return [lerp(c0[0], c1[0], f), lerp(c0[1], c1[1], f), lerp(c0[2], c1[2], f)];
    }
  }
  return stops[stops.length - 1][1];
}

const RAMPS = {
  dual: [
    [0.0, [0.08, 0.36, 0.72]],
    [0.24, [0.22, 0.64, 0.90]],
    [0.43, [0.42, 0.44, 0.47]],
    [0.50, [0.48, 0.46, 0.43]],
    [0.58, [0.64, 0.54, 0.38]],
    [0.76, [0.89, 0.48, 0.18]],
    [1.0, [0.86, 0.20, 0.18]],
  ],
  fire: [
    [0.0, [0.34, 0.35, 0.38]],
    [0.36, [0.85, 0.70, 0.36]],
    [0.68, [0.90, 0.45, 0.17]],
    [1.0, [0.86, 0.18, 0.16]],
  ],
  frost: [
    [0.0, [0.36, 0.37, 0.40]],
    [0.36, [0.42, 0.68, 0.86]],
    [0.72, [0.20, 0.58, 0.92]],
    [1.0, [0.08, 0.32, 0.72]],
  ],
  t_c: [
    [0.0, [0.09, 0.34, 0.74]],
    [0.28, [0.24, 0.66, 0.92]],
    [0.55, [0.58, 0.60, 0.56]],
    [0.80, [0.89, 0.62, 0.28]],
    [1.0, [0.86, 0.24, 0.20]],
  ],
  wind: [
    [0.0, [0.22, 0.26, 0.32]],
    [0.36, [0.22, 0.62, 0.58]],
    [0.68, [0.89, 0.74, 0.38]],
    [1.0, [0.88, 0.24, 0.22]],
  ],
  rh: [
    [0.0, [0.86, 0.25, 0.19]],
    [0.34, [0.89, 0.66, 0.29]],
    [0.68, [0.34, 0.68, 0.62]],
    [1.0, [0.16, 0.52, 0.84]],
  ],
  delta: [
    [0.0, [0.16, 0.54, 0.92]],
    [0.5, [0.42, 0.43, 0.46]],
    [1.0, [0.90, 0.26, 0.22]],
  ],
};

const LEGEND_META = {
  dual: {
    title: 'DUAL · HELADA ← 0 → FUEGO',
    grad: 'linear-gradient(90deg, #145cb8 0%, #38a3e6 25%, #7a756e 50%, #e37a2e 76%, #db332e 100%)',
    min: 'Helada 100',
    mid: '0',
    max: 'Fuego 100',
  },
  fire: {
    title: 'PELIGRO DE FUEGO (0–100)',
    grad: 'linear-gradient(90deg, #575961 0%, #d9b35c 36%, #e6732b 68%, #db2e29 100%)',
    min: '0',
    mid: '50',
    max: '100 Crítico',
  },
  frost: {
    title: 'HELADA NOCTURNA (0–100)',
    grad: 'linear-gradient(90deg, #5c5e66 0%, #6badde 36%, #3394eb 72%, #1452b8 100%)',
    min: '0',
    mid: '50',
    max: '100 Severa',
  },
  t_c: {
    title: 'TEMPERATURA 2 M (°C)',
    grad: 'linear-gradient(90deg, #1757bd 0%, #3da8eb 28%, #94998f 55%, #e39e47 80%, #db3d33 100%)',
    min: '−8°C',
    mid: '+8°C',
    max: '+24°C',
  },
  wind: {
    title: 'VIENTO 10 M (M/S)',
    grad: 'linear-gradient(90deg, #384252 0%, #389e94 36%, #e3bd61 68%, #e03d38 100%)',
    min: '0',
    mid: '6.5',
    max: '13+ m/s',
  },
  rh: {
    title: 'HUMEDAD RELATIVA (%)',
    grad: 'linear-gradient(90deg, #db4030 0%, #e3a84a 34%, #57ad9e 68%, #2985d6 100%)',
    min: '10% Seco',
    mid: '55%',
    max: '100%',
  },
};

function valueToRGB(layer, source, valModel, valGfs) {
  if (source === 'delta') {
    const diff = valModel - valGfs;
    const scale = layer === 't_c' ? 8.0 : layer === 'wind' ? 6.0 : layer === 'rh' ? 35.0 : 50.0;
    return sampleRamp(RAMPS.delta, clamp01(0.5 + diff / (2.0 * scale)));
  }
  const v = source === 'gfs' ? valGfs : valModel;
  switch (layer) {
    case 'dual': return sampleRamp(RAMPS.dual, (v + 100) / 200);
    case 'fire': return sampleRamp(RAMPS.fire, v / 100);
    case 'frost': return sampleRamp(RAMPS.frost, v / 100);
    case 't_c': return sampleRamp(RAMPS.t_c, (v + 8) / 32);
    case 'wind': return sampleRamp(RAMPS.wind, v / 13);
    case 'rh': return sampleRamp(RAMPS.rh, (v - 10) / 90);
    default: return [0.46, 0.47, 0.50];
  }
}

// ── Shaders GLSL del Centro de Mando 3D (bicúbico 140×70 + curvas 500 m + simulador) ──
const CMD_TERRAIN_VERT = /* glsl */ `
  attribute float aElevM;
  attribute float aAO;
  varying vec2 vUv;
  varying vec3 vNormalW;
  varying vec3 vWorldPos;
  varying float vElevM;
  varying float vAO;
  void main() {
    vUv = uv;
    vElevM = aElevM;
    vAO = aAO;
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    vNormalW = normalize(mat3(modelMatrix) * normal);
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const CMD_TERRAIN_FRAG = /* glsl */ `
  uniform sampler2D uDataTex;
  uniform sampler2D uOverlayTex;
  uniform vec2 uDataSize;
  uniform float uShowSnowCap;
  uniform float uTime;
  uniform vec3 uFogColor;
  uniform vec3 uContourColor;
  uniform float uAmbientBoost;

  varying vec2 vUv;
  varying vec3 vNormalW;
  varying vec3 vWorldPos;
  varying float vElevM;
  varying float vAO;

  vec3 srgbToLin(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
  }

  void main() {
    vec3 N = normalize(vNormalW);
    vec3 L1 = normalize(vec3(0.65, 0.72, 0.34));
    vec3 L2 = normalize(vec3(-0.62, 0.45, -0.58));

    vec2 uvData = (vUv * (uDataSize - 1.0) + 0.5) / uDataSize;
    vec3 dataCol = srgbToLin(texture2D(uDataTex, uvData).rgb);
    vec4 ov = texture2D(uOverlayTex, uvData);

    // Nieve discreta sobre casquetes > 4,900 m en modo Dual para anclar la geografía
    float slope = clamp(1.0 - N.y, 0.0, 1.0);
    float snowMask = smoothstep(4850.0, 5280.0, vElevM) * (1.0 - smoothstep(0.45, 0.75, slope)) * uShowSnowCap;
    vec3 baseAlbedo = mix(dataCol, srgbToLin(vec3(0.94, 0.96, 0.98)), snowMask * 0.64);

    // Iluminación topográfica mate de alto contraste adaptada a Modo Claro / Oscuro
    float diff1 = clamp((dot(N, L1) + 0.22) / 1.22, 0.0, 1.0);
    float diff2 = clamp(dot(N, L2) * 0.5 + 0.5, 0.0, 1.0);
    vec3 ambient = (vec3(0.22, 0.26, 0.32) + vec3(uAmbientBoost)) * (0.80 + 0.22 * vAO);
    vec3 lit = baseAlbedo * (ambient + vec3(1.0, 0.96, 0.90) * diff1 * 1.14 * (0.80 + 0.20 * vAO) + vec3(0.45, 0.56, 0.72) * diff2 * 0.36);

    // Curvas topográficas arquitectónicas cada 500 m y 1,000 m
    float c500 = abs(fract(vElevM / 500.0 + 0.5) - 0.5);
    float line500 = 1.0 - smoothstep(0.0, max(fwidth(vElevM / 500.0) * 1.2, 0.014), c500);
    float c1000 = abs(fract(vElevM / 1000.0 + 0.5) - 0.5);
    float line1000 = 1.0 - smoothstep(0.0, max(fwidth(vElevM / 1000.0) * 1.4, 0.012), c1000);
    lit = mix(lit, srgbToLin(uContourColor), clamp(line500 * 0.16 + line1000 * 0.22, 0.0, 0.38));

    // Resaltado dinámico de umbrales del usuario (G = Helada <= umbral, B = Viento >= umbral)
    if (ov.g > 0.08) {
      lit = mix(lit, srgbToLin(vec3(0.10, 0.62, 0.96)), ov.g * 0.58);
    }
    if (ov.b > 0.08) {
      lit = mix(lit, srgbToLin(vec3(0.90, 0.72, 0.26)), ov.b * 0.56);
    }

    // Simulador 3D de propagación de incendio (+1h carmesí -> +3h ámbar -> +6h ocre)
    if (ov.r > 0.08) {
      float pulse = 0.86 + 0.14 * sin(uTime * 3.2 - ov.r * 6.0);
      vec3 c6h = srgbToLin(vec3(0.92, 0.68, 0.24));
      vec3 c3h = srgbToLin(vec3(0.96, 0.38, 0.14));
      vec3 c1h = srgbToLin(vec3(0.98, 0.18, 0.20));
      vec3 simCol = ov.r > 0.78 ? c1h : (ov.r > 0.50 ? c3h : c6h);
      lit = mix(lit, simCol * (1.05 * pulse), clamp(ov.r * 0.88 + 0.18, 0.0, 0.92));
    }

    // Bruma atmosférica sutil sincronizada con el tema Claro / Oscuro
    float dist = length(cameraPosition - vWorldPos);
    float fog = clamp(1.0 - exp(-pow(dist * 0.0062, 1.55)), 0.0, 0.78);
    vec3 fogCol = srgbToLin(uFogColor);
    lit = mix(lit, fogCol, fog);

    gl_FragColor = vec4(lit, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

// ── Motor 3D del Centro de Mando (CordilleraTwin3D) ─────────────────────────
class CordilleraTwin3D {
  constructor(canvas, container) {
    this.canvas = canvas;
    this.container = container;
    this.rows = 70;
    this.cols = 35;
    this.hiRows = 140;
    this.hiCols = 70;
    this.scaleX = 0.66;
    this.scaleZ = 0.66;
    this.elevScale = 0.0022;

    this.theme = STATE.theme || 'light';
    const isLight = this.theme === 'light';
    const stageHex = isLight ? 0xe8ecf2 : 0x0d1016;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(stageHex);
    this.scene.fog = new THREE.FogExp2(stageHex, 0.0052);

    const w = container.clientWidth || 900;
    const h = container.clientHeight || 560;
    this.camera = new THREE.PerspectiveCamera(41, w / h, 0.1, 260);
    this.defaultCamPos = new THREE.Vector3(-24, 24, 29);
    this.defaultTarget = new THREE.Vector3(0, 4.9, 0);
    this.camera.position.copy(this.defaultCamPos);

    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h, false);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;
    if ('outputColorSpace' in this.renderer && THREE.SRGBColorSpace) {
      this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    }

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.maxPolarAngle = Math.PI * 0.475;
    this.controls.minDistance = 10;
    this.controls.maxDistance = 88;
    this.controls.target.copy(this.defaultTarget);

    // Iluminación para pines y zócalo
    const hemi = new THREE.HemisphereLight(0xdce8f7, 0x263447, 0.95);
    this.scene.add(hemi);
    const sun = new THREE.DirectionalLight(0xfff4e0, 1.25);
    sun.position.set(24, 38, 18);
    this.scene.add(sun);

    this.terrainMesh = null;
    this.terrainMat = null;
    this.skirtMesh = null;
    this.dataTex = null;
    this.dataBuf = null;
    this.overlayTex = null;
    this.overlayBuf = null;
    this.hiDem = null;
    this.dem = null;

    this.pinGroup = new THREE.Group();
    this.scene.add(this.pinGroup);
    this.pinLookup = new Map();

    this.simGroup = new THREE.Group();
    this.scene.add(this.simGroup);

    this.labelLayer = document.getElementById('map-labels');
    this.anchorIds = new Set(['huaraz', 'pnh_llanganuco', 'pnh_quilcayhuanca', 'pnh_carpa_pastoruri', 'caraz', 'pariacoto']);
    this.labelNodes = new Map();
    this.compassLabel = null;
    this.selectedZoneId = null;

    this.windCount = 460;
    this.windParticles = [];
    this.windLines = null;
    this.currentU = null;
    this.currentV = null;

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2(-9, -9);
    this.pointerDownPos = { x: 0, y: 0 };
    this.cameraLerp = null;
    this.elapsed = 0;

    this._bindEvents();
  }

  cellToWorld(r, c, elevM = 0) {
    const x = (c - (this.cols - 1) / 2) * this.scaleX;
    const z = ((this.rows - 1) / 2 - r) * this.scaleZ;
    const y = Math.max(0, elevM) * this.elevScale;
    return new THREE.Vector3(x, y, z);
  }

  worldToCell(pt) {
    const c = Math.round(pt.x / this.scaleX + (this.cols - 1) / 2);
    const r = Math.round((this.rows - 1) / 2 - pt.z / this.scaleZ);
    return { r: clamp(r, 0, this.rows - 1), c: clamp(c, 0, this.cols - 1) };
  }

  sampleHiElev(r, c) {
    if (!this.hiDem) return this.dem ? this.dem[clamp(Math.round(r), 0, this.rows - 1)][clamp(Math.round(c), 0, this.cols - 1)] : 0;
    const hr = clamp((r / (this.rows - 1)) * (this.hiRows - 1), 0, this.hiRows - 1);
    const hc = clamp((c / (this.cols - 1)) * (this.hiCols - 1), 0, this.hiCols - 1);
    const r0 = Math.floor(hr), c0 = Math.floor(hc);
    const r1 = Math.min(this.hiRows - 1, r0 + 1), c1 = Math.min(this.hiCols - 1, c0 + 1);
    const fr = hr - r0, fc = hc - c0;
    const a = this.hiDem[r0 * this.hiCols + c0] * (1 - fc) + this.hiDem[r0 * this.hiCols + c1] * fc;
    const b = this.hiDem[r1 * this.hiCols + c0] * (1 - fc) + this.hiDem[r1 * this.hiCols + c1] * fc;
    return a * (1 - fr) + b * fr;
  }

  buildTerrain(grid, zones, bases) {
    this.dem = grid.dem;
    this.rows = grid.rows;
    this.cols = grid.cols;

    if (this.terrainMesh) {
      this.scene.remove(this.terrainMesh);
      this.terrainMesh.geometry.dispose();
      this.terrainMat.dispose();
    }
    if (this.skirtMesh) {
      this.scene.remove(this.skirtMesh);
      this.skirtMesh.geometry.dispose();
    }
    if (this.dataTex) this.dataTex.dispose();
    if (this.overlayTex) this.overlayTex.dispose();

    // Texturas de datos (70×35 LinearFilter) y overlays (simulador + umbrales)
    this.dataBuf = new Uint8Array(this.rows * this.cols * 4);
    this.dataTex = new THREE.DataTexture(this.dataBuf, this.cols, this.rows, THREE.RGBAFormat, THREE.UnsignedByteType);
    this.dataTex.minFilter = THREE.LinearFilter;
    this.dataTex.magFilter = THREE.LinearFilter;
    this.dataTex.wrapS = THREE.ClampToEdgeWrapping;
    this.dataTex.wrapT = THREE.ClampToEdgeWrapping;

    this.overlayBuf = new Uint8Array(this.rows * this.cols * 4);
    this.overlayTex = new THREE.DataTexture(this.overlayBuf, this.cols, this.rows, THREE.RGBAFormat, THREE.UnsignedByteType);
    this.overlayTex.minFilter = THREE.LinearFilter;
    this.overlayTex.magFilter = THREE.LinearFilter;
    this.overlayTex.wrapS = THREE.ClampToEdgeWrapping;
    this.overlayTex.wrapT = THREE.ClampToEdgeWrapping;

    // Remuestreo bicúbico 140×70 + micro-arista alpina sutil sobre cumbres
    const hiR = this.hiRows;
    const hiC = this.hiCols;
    const total = hiR * hiC;
    const hiDem = new Float32Array(total);

    for (let hr = 0; hr < hiR; hr++) {
      const r = (hr / (hiR - 1)) * (this.rows - 1);
      const edgeR = smoothstep(0, 3, Math.min(hr, hiR - 1 - hr));
      for (let hc = 0; hc < hiC; hc++) {
        const c = (hc / (hiC - 1)) * (this.cols - 1);
        const edgeC = smoothstep(0, 3, Math.min(hc, hiC - 1 - hc));
        const elev = clamp(sampleBicubic(this.dem, this.rows, this.cols, r, c), 0, 5880);
        const ridge = ridgeMicro(c * 0.45, r * 0.45) * 44.0 * smoothstep(3300, 4900, elev) * edgeR * edgeC;
        hiDem[hr * hiC + hc] = Math.max(0, elev + ridge);
      }
    }
    this.hiDem = hiDem;

    const positions = new Float32Array(total * 3);
    const uvs = new Float32Array(total * 2);
    const elevAttr = new Float32Array(total);
    const aoAttr = new Float32Array(total);

    for (let hr = 0; hr < hiR; hr++) {
      const r = (hr / (hiR - 1)) * (this.rows - 1);
      const vCoord = hr / (hiR - 1);
      for (let hc = 0; hc < hiC; hc++) {
        const c = (hc / (hiC - 1)) * (this.cols - 1);
        const uCoord = hc / (hiC - 1);
        const vi = hr * hiC + hc;
        const elevM = hiDem[vi];
        const p = this.cellToWorld(r, c, elevM);
        positions[vi * 3] = p.x;
        positions[vi * 3 + 1] = p.y;
        positions[vi * 3 + 2] = p.z;
        uvs[vi * 2] = uCoord;
        uvs[vi * 2 + 1] = vCoord;
        elevAttr[vi] = elevM;

        const rad = 3;
        const mean = (
          hiDem[Math.max(0, hr - rad) * hiC + hc] +
          hiDem[Math.min(hiR - 1, hr + rad) * hiC + hc] +
          hiDem[hr * hiC + Math.max(0, hc - rad)] +
          hiDem[hr * hiC + Math.min(hiC - 1, hc + rad)]
        ) * 0.25;
        aoAttr[vi] = clamp(0.92 + (elevM - mean) / 520.0 * 0.28, 0.68, 1.08);
      }
    }

    const indices = new Uint32Array((hiR - 1) * (hiC - 1) * 6);
    let ptr = 0;
    for (let hr = 0; hr < hiR - 1; hr++) {
      for (let hc = 0; hc < hiC - 1; hc++) {
        const a = hr * hiC + hc;
        const b = a + 1;
        const d = (hr + 1) * hiC + hc;
        const e = d + 1;
        indices[ptr++] = a; indices[ptr++] = b; indices[ptr++] = d;
        indices[ptr++] = b; indices[ptr++] = e; indices[ptr++] = d;
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    geo.setAttribute('aElevM', new THREE.BufferAttribute(elevAttr, 1));
    geo.setAttribute('aAO', new THREE.BufferAttribute(aoAttr, 1));
    geo.setIndex(new THREE.BufferAttribute(indices, 1));
    geo.computeVertexNormals();

    const isLight = this.theme === 'light';
    this.terrainMat = new THREE.ShaderMaterial({
      uniforms: {
        uDataTex: { value: this.dataTex },
        uOverlayTex: { value: this.overlayTex },
        uDataSize: { value: new THREE.Vector2(this.cols, this.rows) },
        uShowSnowCap: { value: 1.0 },
        uTime: { value: 0.0 },
        uFogColor: { value: new THREE.Color(isLight ? 0xe8ecf2 : 0x0d1016) },
        uContourColor: { value: new THREE.Color(isLight ? 0x161922 : 0xebe3d1) },
        uAmbientBoost: { value: isLight ? 0.24 : 0.0 },
      },
      vertexShader: CMD_TERRAIN_VERT,
      fragmentShader: CMD_TERRAIN_FRAG,
      side: THREE.DoubleSide,
    });

    this.terrainMesh = new THREE.Mesh(geo, this.terrainMat);
    this.scene.add(this.terrainMesh);

    this._buildTerrainSkirt(positions);
    this._buildPins(zones, bases);
    this._initWindStreamlines();
    this.setTheme(this.theme);
  }

  setTheme(theme) {
    this.theme = theme === 'dark' ? 'dark' : 'light';
    const isLight = this.theme === 'light';
    const stageHex = isLight ? 0xe8ecf2 : 0x0d1016;

    this.scene.background.setHex(stageHex);
    if (this.scene.fog) this.scene.fog.color.setHex(stageHex);

    if (this.terrainMat) {
      this.terrainMat.uniforms.uFogColor.value.setHex(stageHex);
      this.terrainMat.uniforms.uContourColor.value.setHex(isLight ? 0x161922 : 0xebe3d1);
      this.terrainMat.uniforms.uAmbientBoost.value = isLight ? 0.24 : 0.0;
    }
    if (this.skirtMesh && this.skirtMesh.material) {
      this.skirtMesh.material.color.setHex(isLight ? 0xcbd2de : 0x161b24);
    }
    if (this.windLines && this.windLines.material) {
      this.windLines.material.color.setHex(isLight ? 0x14171f : 0xf4f0e4);
      this.windLines.material.opacity = isLight ? 0.62 : 0.56;
    }
    for (const item of this.pinLookup.values()) {
      if (item.stemMat) {
        item.stemMat.color.setHex(isLight ? 0x18181b : 0xe4e4e7);
      }
    }
  }

  _buildTerrainSkirt(positions) {
    const hiR = this.hiRows, hiC = this.hiCols;
    const verts = [];
    const pushQuad = (i1, i2) => {
      const x1 = positions[i1 * 3], y1 = positions[i1 * 3 + 1], z1 = positions[i1 * 3 + 2];
      const x2 = positions[i2 * 3], y2 = positions[i2 * 3 + 1], z2 = positions[i2 * 3 + 2];
      verts.push(x1, y1, z1, x1, -0.35, z1, x2, y2, z2);
      verts.push(x2, y2, z2, x1, -0.35, z1, x2, -0.35, z2);
    };
    for (let c = 0; c < hiC - 1; c++) {
      pushQuad(c, c + 1);
      const off = (hiR - 1) * hiC;
      pushQuad(off + c + 1, off + c);
    }
    for (let r = 0; r < hiR - 1; r++) {
      pushQuad((r + 1) * hiC, r * hiC);
      pushQuad(r * hiC + (hiC - 1), (r + 1) * hiC + (hiC - 1));
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
    g.computeVertexNormals();
    const m = new THREE.MeshStandardMaterial({ color: 0x161b24, roughness: 0.94, side: THREE.DoubleSide });
    this.skirtMesh = new THREE.Mesh(g, m);
    this.scene.add(this.skirtMesh);
  }

  _buildPins(zones, bases) {
    while (this.pinGroup.children.length) this.pinGroup.remove(this.pinGroup.children[0]);
    this.pinLookup.clear();

    const stemGeo = new THREE.CylinderGeometry(0.045, 0.045, 1.45, 6);
    const headGeo = new THREE.SphereGeometry(0.24, 12, 12);
    const baseGeo = new THREE.BoxGeometry(0.30, 0.30, 0.30);

    for (const z of zones) {
      const elev = this.sampleHiElev(z.row, z.col);
      const pos = this.cellToWorld(z.row, z.col, elev);
      const grp = new THREE.Group();
      grp.position.set(pos.x, pos.y, pos.z);

      const stemMat = new THREE.MeshBasicMaterial({ color: this.theme === 'light' ? 0x18181b : 0xe4e4e7 });
      const headMat = new THREE.MeshStandardMaterial({ color: 0xfafafa, roughness: 0.32 });
      const stem = new THREE.Mesh(stemGeo, stemMat);
      stem.position.y = 0.72;
      const head = new THREE.Mesh(headGeo, headMat);
      head.position.y = 1.52;
      head.userData = { zoneId: z.id };

      grp.add(stem, head);
      this.pinGroup.add(grp);
      this.pinLookup.set(z.id, { group: grp, head, headMat, stemMat, zone: z });
    }

    const baseMat = new THREE.MeshStandardMaterial({ color: 0xe2be63, roughness: 0.42 });
    for (const b of bases) {
      const elev = this.sampleHiElev(b.row, b.col);
      const pos = this.cellToWorld(b.row, b.col, elev);
      const box = new THREE.Mesh(baseGeo, baseMat);
      box.position.set(pos.x, pos.y + 0.22, pos.z);
      this.pinGroup.add(box);
    }

    if (this.labelLayer) {
      this.labelLayer.innerHTML = '';
      this.labelNodes.clear();
      for (const z of zones) {
        const el = document.createElement('div');
        el.className = 'map-label';
        el.textContent = z.name.replace('PNH · ', '');
        this.labelLayer.appendChild(el);
        this.labelNodes.set(z.id, el);
      }
      const nEl = document.createElement('div');
      nEl.className = 'map-label compass-n';
      nEl.textContent = 'N ↑';
      this.labelLayer.appendChild(nEl);
      this.compassLabel = nEl;
    }
  }

  _initWindStreamlines() {
    if (this.windLines) {
      this.scene.remove(this.windLines);
      this.windLines.geometry.dispose();
    }
    this.windParticles = [];
    for (let i = 0; i < this.windCount; i++) {
      this.windParticles.push({
        r: Math.random() * (this.rows - 1),
        c: Math.random() * (this.cols - 1),
        life: Math.random() * 60,
      });
    }
    const pos = new Float32Array(this.windCount * 2 * 3);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    const mat = new THREE.LineBasicMaterial({ color: 0xf4f0e4, transparent: true, opacity: 0.56 });
    this.windLines = new THREE.LineSegments(geo, mat);
    this.scene.add(this.windLines);
  }

  updateField(payload, hourIdx, layer, source) {
    if (!this.dataTex || !payload) return;
    const mGrid = payload.fields_3km[layer][hourIdx];
    const gGrid = payload.fields_gfs[layer][hourIdx];
    const buf = this.dataBuf;

    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const [cr, cg, cb] = valueToRGB(layer, source, mGrid[r][c], gGrid[r][c]);
        const idx = (r * this.cols + c) * 4;
        buf[idx] = Math.round(cr * 255);
        buf[idx + 1] = Math.round(cg * 255);
        buf[idx + 2] = Math.round(cb * 255);
        buf[idx + 3] = 255;
      }
    }
    this.dataTex.needsUpdate = true;
    if (this.terrainMat) {
      this.terrainMat.uniforms.uShowSnowCap.value = (layer === 'dual' && source !== 'delta') ? 1.0 : 0.0;
    }

    const windFields = source === 'gfs' ? payload.fields_gfs : payload.fields_3km;
    this.currentU = windFields.u[hourIdx];
    this.currentV = windFields.v[hourIdx];

    // Recolorea pines según peligro actual en la hora activa
    const fireH = payload.fields_3km.fire[hourIdx];
    const frostH = payload.fields_3km.frost[hourIdx];
    for (const [zid, item] of this.pinLookup.entries()) {
      const { row, col } = item.zone;
      const fi = fireH[row][col];
      const fr = frostH[row][col];
      if (zid === this.selectedZoneId) {
        item.headMat.color.setHex(0xe2be63);
        item.head.scale.setScalar(1.42);
      } else if (fi >= 55) {
        item.headMat.color.setHex(0xe5484d);
        item.head.scale.setScalar(1.15);
      } else if (fr >= 55) {
        item.headMat.color.setHex(0x38bdf8);
        item.head.scale.setScalar(1.12);
      } else {
        item.headMat.color.setHex(0xd4d4d8);
        item.head.scale.setScalar(0.88);
      }
    }

    this.updateOverlays();
  }

  updateOverlays() {
    if (!this.overlayTex || !STATE.payload) return;
    const buf = this.overlayBuf;
    buf.fill(0);

    const payload = STATE.payload;
    const h = STATE.hourIdx;

    // 1. Umbrales dinámicos del usuario (G = Helada, B = Viento)
    let frostCount = 0;
    let windCount = 0;
    const tGrid = payload.fields_3km.t_c[h];
    const wGrid = payload.fields_3km.wind[h];
    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const isF = tGrid[r][c] <= STATE.frostThreshC && this.dem[r][c] <= 4750;
        const isW = wGrid[r][c] >= STATE.windThreshMs;
        if (isF) frostCount++;
        if (isW) windCount++;
        if (STATE.threshHighlight) {
          const idx = (r * this.cols + c) * 4;
          if (isF) buf[idx + 1] = 225;
          if (isW) buf[idx + 2] = 225;
        }
      }
    }
    const sumEl = document.getElementById('thresh-live-summary');
    if (sumEl) {
      sumEl.textContent = `Celdas activas: ${frostCount} helada · ${windCount} viento`;
    }

    // 2. Pluma del simulador de propagación de incendio (+1h / +3h / +6h) en canal R
    if (STATE.simulation) {
      const h6 = STATE.simulation.horizons.h6.model_3km.cells || [];
      for (const cell of h6) {
        const idx = (cell.r * this.cols + cell.c) * 4;
        const band = cell.hr <= 1 ? 255 : cell.hr <= 3 ? 175 : 112;
        buf[idx] = Math.max(buf[idx], band);
      }
    }

    this.overlayTex.needsUpdate = true;
  }

  renderSimulationMarkers(sim) {
    while (this.simGroup.children.length) {
      const ch = this.simGroup.children[0];
      this.simGroup.remove(ch);
      if (ch.geometry) ch.geometry.dispose();
      if (ch.material) ch.material.dispose();
    }
    if (!sim) return;

    const ig = sim.ignition;
    const igElev = this.sampleHiElev(ig.row, ig.col);
    const igPos = this.cellToWorld(ig.row, ig.col, igElev);

    // Baliza vertical carmesí en el punto de ignición
    const spireGeo = new THREE.CylinderGeometry(0.06, 0.16, 3.8, 10);
    const spireMat = new THREE.MeshBasicMaterial({ color: 0xe5484d, transparent: true, opacity: 0.92 });
    const spire = new THREE.Mesh(spireGeo, spireMat);
    spire.position.set(igPos.x, igPos.y + 1.9, igPos.z);
    this.simGroup.add(spire);

    const ringGeo = new THREE.RingGeometry(0.45, 0.65, 28);
    ringGeo.rotateX(-Math.PI * 0.5);
    const ringMat = new THREE.MeshBasicMaterial({ color: 0xf87171, side: THREE.DoubleSide });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.position.set(igPos.x, igPos.y + 0.18, igPos.z);
    this.simGroup.add(ring);

    // Arco 3D dorado->carmesí desde la base COER/SERNANP más cercana
    const base = sim.dispatch?.base;
    if (base) {
      const bElev = this.sampleHiElev(base.row, base.col);
      const start = this.cellToWorld(base.row, base.col, bElev).add(new THREE.Vector3(0, 0.4, 0));
      const end = igPos.clone().add(new THREE.Vector3(0, 0.35, 0));
      const dist = start.distanceTo(end);
      const mid = start.clone().lerp(end, 0.5);
      mid.y = Math.max(start.y, end.y) + clamp(dist * 0.35, 2.2, 6.2);

      const curve = new THREE.QuadraticBezierCurve3(start, mid, end);
      const tubeGeo = new THREE.TubeGeometry(curve, 36, 0.085, 8, false);
      const tubeMat = new THREE.MeshBasicMaterial({ color: 0xe2be63 });
      this.simGroup.add(new THREE.Mesh(tubeGeo, tubeMat));
    }
  }

  focusZone(zone) {
    this.selectedZoneId = zone.id;
    const elev = this.sampleHiElev(zone.row, zone.col);
    const target = this.cellToWorld(zone.row, zone.col, elev);
    const camPos = new THREE.Vector3(target.x - 12.5, Math.max(target.y + 9.2, 13.5), target.z + 13.5);
    this.cameraLerp = {
      t: 0,
      fromPos: this.camera.position.clone(),
      toPos: camPos,
      fromTarget: this.controls.target.clone(),
      toTarget: target,
    };
  }

  resetCamera() {
    this.cameraLerp = {
      t: 0,
      fromPos: this.camera.position.clone(),
      toPos: this.defaultCamPos.clone(),
      fromTarget: this.controls.target.clone(),
      toTarget: this.defaultTarget.clone(),
    };
  }

  setWindVisible(v) {
    if (this.windLines) this.windLines.visible = v;
  }

  setPinsVisible(v) {
    this.pinGroup.visible = v;
    if (this.labelLayer) this.labelLayer.style.display = v ? 'block' : 'none';
  }

  _stepWind() {
    if (!this.windLines || !this.windLines.visible || !this.currentU || !this.currentV || !this.dem) return;
    const pos = this.windLines.geometry.attributes.position.array;
    const rows = this.rows;
    const cols = this.cols;

    for (let i = 0; i < this.windCount; i++) {
      const p = this.windParticles[i];
      const ri = clamp(Math.floor(p.r), 0, rows - 1);
      const ci = clamp(Math.floor(p.c), 0, cols - 1);
      const u = this.currentU[ri][ci];
      const v = this.currentV[ri][ci];
      const speed = Math.hypot(u, v);

      const elev = this.sampleHiElev(p.r, p.c) + 190;
      const w0 = this.cellToWorld(p.r, p.c, elev);
      const dr = v * 0.042;
      const dc = u * 0.042;
      const nr = p.r + dr;
      const nc = p.c + dc;
      const elev1 = this.sampleHiElev(clamp(nr, 0, rows - 1), clamp(nc, 0, cols - 1)) + 190;
      const w1 = this.cellToWorld(p.r + dr * 3.8, p.c + dc * 3.8, elev1);

      const idx = i * 6;
      pos[idx] = w0.x; pos[idx + 1] = w0.y; pos[idx + 2] = w0.z;
      pos[idx + 3] = w1.x; pos[idx + 4] = w1.y; pos[idx + 5] = w1.z;

      p.r = nr; p.c = nc; p.life -= 1;
      if (p.life <= 0 || p.r < 0 || p.r >= rows - 1 || p.c < 0 || p.c >= cols - 1 || speed < 0.2) {
        p.r = Math.random() * (rows - 1);
        p.c = Math.random() * (cols - 1);
        p.life = 30 + Math.random() * 55;
      }
    }
    this.windLines.geometry.attributes.position.needsUpdate = true;
  }

  _updateLabels() {
    if (!this.labelLayer || !this.pinGroup.visible) return;
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    const v = new THREE.Vector3();

    for (const [zid, item] of this.pinLookup.entries()) {
      const el = this.labelNodes.get(zid);
      if (!el) continue;
      const show = zid === this.selectedZoneId || this.anchorIds.has(zid);
      if (!show) {
        el.style.opacity = '0';
        continue;
      }
      v.copy(item.group.position);
      v.y += 1.95;
      v.project(this.camera);
      if (v.z > 1) {
        el.style.opacity = '0';
        continue;
      }
      const x = (v.x * 0.5 + 0.5) * w;
      const y = (-v.y * 0.5 + 0.5) * h;
      if (x < 40 || x > w - 40 || y < 50 || y > h - 56) {
        el.style.opacity = '0';
        continue;
      }
      el.style.opacity = zid === this.selectedZoneId ? '1' : '0.84';
      el.classList.toggle('selected', zid === this.selectedZoneId);
      el.style.left = `${x.toFixed(1)}px`;
      el.style.top = `${y.toFixed(1)}px`;
    }

    if (this.compassLabel) {
      const northPt = this.cellToWorld(this.rows - 1, (this.cols - 1) / 2, 3400);
      northPt.project(this.camera);
      if (northPt.z <= 1) {
        const nx = (northPt.x * 0.5 + 0.5) * w;
        const ny = (-northPt.y * 0.5 + 0.5) * h;
        this.compassLabel.style.opacity = (nx > 30 && nx < w - 30 && ny > 45 && ny < h - 45) ? '0.88' : '0';
        this.compassLabel.style.left = `${nx.toFixed(1)}px`;
        this.compassLabel.style.top = `${ny.toFixed(1)}px`;
      } else {
        this.compassLabel.style.opacity = '0';
      }
    }
  }

  _bindEvents() {
    const onResize = () => {
      const w = this.container.clientWidth || 800;
      const h = this.container.clientHeight || 520;
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h, false);
    };
    window.addEventListener('resize', onResize);
    if (typeof ResizeObserver !== 'undefined') {
      new ResizeObserver(onResize).observe(this.container);
    }

    this.canvas.addEventListener('pointerdown', (ev) => {
      this.pointerDownPos = { x: ev.clientX, y: ev.clientY };
    });

    this.canvas.addEventListener('pointermove', (ev) => {
      const rect = this.canvas.getBoundingClientRect();
      this.pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      this._probeTerrain();
    });

    this.canvas.addEventListener('click', (ev) => {
      // Ignora drags de OrbitControls
      if (Math.hypot(ev.clientX - this.pointerDownPos.x, ev.clientY - this.pointerDownPos.y) > 6) return;

      const rect = this.canvas.getBoundingClientRect();
      this.pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      this.raycaster.setFromCamera(this.pointer, this.camera);

      // Si modo Simular Fuego está activo o Shift+Clic -> ignición en la celda 3D
      if (STATE.simPickingMode || ev.shiftKey) {
        if (!this.terrainMesh) return;
        const hits = this.raycaster.intersectObject(this.terrainMesh, false);
        if (hits.length > 0) {
          const { r, c } = this.worldToCell(hits[0].point);
          runWildfireSimulation(r, c, STATE.hourIdx);
        }
        return;
      }

      // Clic en un pin de zona
      const heads = Array.from(this.pinLookup.values()).map((x) => x.head);
      const hits = this.raycaster.intersectObjects(heads, false);
      if (hits.length > 0 && hits[0].object.userData.zoneId) {
        selectZone(hits[0].object.userData.zoneId, true);
      }
    });
  }

  _probeTerrain() {
    if (!this.terrainMesh || !STATE.payload) return;
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObject(this.terrainMesh, false);
    const probeEl = document.getElementById('hud-probe');
    if (!probeEl) return;
    if (!hits.length) return;

    const { r, c } = this.worldToCell(hits[0].point);
    const p = STATE.payload;
    const h = STATE.hourIdx;
    const elev = Math.round(p.grid.dem[r][c]);
    const t3 = p.fields_3km.t_c[h][r][c];
    const rh3 = p.fields_3km.rh[h][r][c];
    const w3 = p.fields_3km.wind[h][r][c];
    const fi = p.fields_3km.fire[h][r][c];
    const fr = p.fields_3km.frost[h][r][c];
    probeEl.innerHTML =
      `<strong>${elev.toLocaleString('en-US')} m</strong> · ` +
      `T <strong>${t3.toFixed(1)}°C</strong> · ` +
      `RH <strong>${rh3.toFixed(0)}%</strong> · ` +
      `V <strong>${w3.toFixed(1)} m/s</strong> · ` +
      `IFIA <strong class="crimson">${fi.toFixed(0)}</strong> · ` +
      `IHA <strong class="sky">${fr.toFixed(0)}</strong>`;
  }

  animate() {
    requestAnimationFrame(() => this.animate());
    this.elapsed += 0.016;
    if (this.terrainMat) {
      this.terrainMat.uniforms.uTime.value = this.elapsed;
    }
    if (this.cameraLerp) {
      this.cameraLerp.t = Math.min(1, this.cameraLerp.t + 0.06);
      const ease = 1 - Math.pow(1 - this.cameraLerp.t, 3);
      this.camera.position.lerpVectors(this.cameraLerp.fromPos, this.cameraLerp.toPos, ease);
      this.controls.target.lerpVectors(this.cameraLerp.fromTarget, this.cameraLerp.toTarget, ease);
      if (this.cameraLerp.t >= 1) this.cameraLerp = null;
    }
    this.controls.update();
    this._stepWind();
    this._updateLabels();
    this.renderer.render(this.scene, this.camera);
  }
}

let twin3D = null;

// ── Gestión de Tema Claro / Oscuro (sincronizado con DOM, SVG y WebGL Three.js) ──
function applyTheme(nextTheme, persist = true) {
  const theme = nextTheme === 'dark' ? 'dark' : 'light';
  STATE.theme = theme;
  const isDark = theme === 'dark';

  document.documentElement.setAttribute('data-theme', theme);
  document.documentElement.classList.toggle('dark', isDark);

  const btn = document.getElementById('btn-theme-toggle');
  const icon = document.getElementById('theme-icon');
  const label = document.getElementById('theme-label');
  if (icon) icon.textContent = isDark ? '☀' : '☾';
  if (label) label.textContent = isDark ? 'Claro' : 'Oscuro';
  if (btn) btn.setAttribute('aria-label', isDark ? 'Cambiar a modo claro' : 'Cambiar a modo oscuro');

  if (persist) {
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Ignorar si almacenamiento está bloqueado
    }
  }

  if (twin3D) {
    twin3D.setTheme(theme);
  }
  if (STATE.payload) {
    renderDualSparkline(STATE.payload);
    const z = STATE.payload.zones.find((item) => item.id === STATE.selectedZoneId);
    if (z) renderZoneCompareChart(z, STATE.payload);
  }
}

function toggleThemeWithTransition() {
  const next = STATE.theme === 'dark' ? 'light' : 'dark';
  if (!prefersReducedMotion && typeof document.startViewTransition === 'function') {
    document.startViewTransition(() => applyTheme(next, true));
  } else {
    applyTheme(next, true);
  }
}

// ── Gestión de 4 Secciones del Panel Derecho ────────────────────────────────
function setActiveTab(tabName) {
  STATE.activeTab = tabName;
  document.querySelectorAll('.itab').forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', String(active));
  });
  document.querySelectorAll('.tab-panel').forEach((panel) => {
    panel.classList.toggle('active', panel.id === `tab-${tabName}`);
  });
}

// ── Renderizado UI ──────────────────────────────────────────────────────────
function updateLegend(layer, source) {
  const titleEl = document.getElementById('legend-title');
  const barEl = document.getElementById('legend-bar');
  const minEl = document.getElementById('legend-min');
  const midEl = document.getElementById('legend-mid');
  const maxEl = document.getElementById('legend-max');
  if (!titleEl) return;

  if (source === 'delta') {
    titleEl.textContent = `BRECHA · LOCAL − GLOBAL (${layer.toUpperCase()})`;
    barEl.style.background = 'linear-gradient(90deg, #298aeb 0%, #6b6e75 50%, #e64238 100%)';
    minEl.textContent = 'Menor';
    midEl.textContent = '0';
    maxEl.textContent = 'Mayor';
    return;
  }
  const meta = LEGEND_META[layer] || LEGEND_META.dual;
  titleEl.textContent = meta.title;
  barEl.style.background = meta.grad;
  minEl.textContent = meta.min;
  midEl.textContent = meta.mid;
  maxEl.textContent = meta.max;
}

function renderDualSparkline(payload) {
  const svg = document.getElementById('dual-sparkline');
  const axisEl = document.getElementById('timeline-axis');
  if (!svg || !payload) return;

  const isLight = STATE.theme === 'light';
  const gridStroke = isLight ? 'rgba(9,9,11,0.14)' : 'rgba(255,255,255,0.12)';
  const fireStroke = isLight ? '#d63b42' : '#e5484d';
  const frostStroke = isLight ? '#0284c7' : '#38bdf8';
  const cursorStroke = isLight ? '#09090b' : '#e2be63';

  const summary = payload.hourly_summary;
  const n = summary.length;
  const W = 800, H = 54, padY = 6;
  const xFor = (i) => (i / Math.max(1, n - 1)) * W;
  const yFor = (val) => H - padY - (clamp01(val / 100) * (H - padY * 2));

  const firePts = summary.map((s, i) => `${xFor(i).toFixed(1)},${yFor(s.fire_p95).toFixed(1)}`).join(' ');
  const frostPts = summary.map((s, i) => `${xFor(i).toFixed(1)},${yFor(s.frost_p95).toFixed(1)}`).join(' ');
  const curX = xFor(STATE.hourIdx);

  svg.innerHTML = `
    <line x1="0" y1="${yFor(50).toFixed(1)}" x2="${W}" y2="${yFor(50).toFixed(1)}" stroke="${gridStroke}" stroke-dasharray="4 4" />
    <polyline fill="none" stroke="${fireStroke}" stroke-width="2.2" points="${firePts}" />
    <polyline fill="none" stroke="${frostStroke}" stroke-width="2.2" points="${frostPts}" />
    <line x1="${curX.toFixed(1)}" y1="0" x2="${curX.toFixed(1)}" y2="${H}" stroke="${cursorStroke}" stroke-width="2.2" />
  `;

  if (axisEl) {
    const idxs = [0, Math.floor(n * 0.25), Math.floor(n * 0.5), Math.floor(n * 0.75), n - 1];
    axisEl.innerHTML = idxs.map((i) => `<span>${payload.times[i].lima_label}</span>`).join('');
  }
}

function renderZoneCompareChart(zone, payload) {
  const svg = document.getElementById('zone-compare-svg');
  if (!svg || !zone || !payload) return;

  const isLight = STATE.theme === 'light';
  const zeroStroke = isLight ? 'rgba(2,132,199,0.34)' : 'rgba(56,189,248,0.28)';
  const labelMuted = isLight ? '#52525b' : '#7c7c88';
  const t3Color = isLight ? '#0284c7' : '#38bdf8';
  const tgColor = isLight ? '#71717a' : '#64748b';
  const w3Color = isLight ? '#d63b42' : '#f87171';
  const wgColor = isLight ? '#9c7112' : '#e2be63';
  const curColor = isLight ? '#09090b' : '#e2be63';

  const s = zone.series;
  const n = s.t_3km.length;
  const W = 360, H = 112;
  const padL = 28, padR = 26, padT = 8, padB = 18;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const allT = [...s.t_3km, ...s.t_gfs];
  const tMin = Math.floor(Math.min(-4, ...allT) - 1);
  const tMax = Math.ceil(Math.max(16, ...allT) + 1);
  const wMax = Math.ceil(Math.max(10, ...s.wind_3km, ...s.wind_gfs) + 1);

  const x = (i) => padL + (i / Math.max(1, n - 1)) * plotW;
  const yT = (v) => padT + (1 - (v - tMin) / Math.max(1, tMax - tMin)) * plotH;
  const yW = (v) => padT + (1 - v / Math.max(1, wMax)) * plotH;
  const pathOf = (arr, yFn) => arr.map((v, i) => `${i === 0 ? 'M' : 'L'}${x(i).toFixed(1)},${yFn(v).toFixed(1)}`).join(' ');

  const yZero = yT(0);
  const curX = x(STATE.hourIdx);

  svg.innerHTML = `
    <line x1="${padL}" y1="${yZero.toFixed(1)}" x2="${W - padR}" y2="${yZero.toFixed(1)}" stroke="${zeroStroke}" stroke-dasharray="3 3" />
    <text x="${padL - 4}" y="${yZero.toFixed(1)}" text-anchor="end" font-size="8" fill="${t3Color}" font-family="JetBrains Mono,monospace" dominant-baseline="middle">0°</text>
    <text x="${padL - 4}" y="${padT + 4}" text-anchor="end" font-size="8" fill="${labelMuted}" font-family="JetBrains Mono,monospace">${tMax}°</text>
    <text x="${padL - 4}" y="${H - padB}" text-anchor="end" font-size="8" fill="${labelMuted}" font-family="JetBrains Mono,monospace">${tMin}°</text>
    <text x="${W - padR + 4}" y="${padT + 4}" font-size="8" fill="${w3Color}" font-family="JetBrains Mono,monospace">${wMax}m</text>
    <path d="${pathOf(s.t_gfs, yT)}" fill="none" stroke="${tgColor}" stroke-width="1.3" stroke-dasharray="3 3" />
    <path d="${pathOf(s.t_3km, yT)}" fill="none" stroke="${t3Color}" stroke-width="2" />
    <path d="${pathOf(s.wind_gfs, yW)}" fill="none" stroke="${wgColor}" stroke-width="1.2" stroke-dasharray="2 2" opacity="0.78" />
    <path d="${pathOf(s.wind_3km, yW)}" fill="none" stroke="${w3Color}" stroke-width="1.8" />
    <line x1="${curX.toFixed(1)}" y1="${padT}" x2="${curX.toFixed(1)}" y2="${H - padB}" stroke="${curColor}" stroke-width="1.5" />
    <text x="${padL}" y="${H - 4}" font-size="8" fill="${labelMuted}" font-family="JetBrains Mono,monospace">${payload.times[0].lima_label}</text>
    <text x="${W - padR}" y="${H - 4}" text-anchor="end" font-size="8" fill="${labelMuted}" font-family="JetBrains Mono,monospace">${payload.times[n - 1].lima_label}</text>
  `;
}

function renderZoneList() {
  const container = document.getElementById('zone-list');
  if (!container || !STATE.payload) return;

  let zones = STATE.payload.zones.slice();
  if (STATE.searchQuery) {
    const q = STATE.searchQuery.toLowerCase();
    zones = zones.filter((z) =>
      z.name.toLowerCase().includes(q) || (z.province && z.province.toLowerCase().includes(q))
    );
  }
  if (STATE.filter === 'fire') zones.sort((a, b) => b.fire_peak - a.fire_peak);
  else if (STATE.filter === 'frost') zones.sort((a, b) => b.frost_peak - a.frost_peak);
  else if (STATE.filter === 'false_alarm') {
    zones = zones.filter((z) => z.gfs_false_frost_hrs > 0).sort((a, b) => b.gfs_false_frost_hrs - a.gfs_false_frost_hrs);
  }

  container.innerHTML = zones.map((z) => {
    const sel = z.id === STATE.selectedZoneId ? ' selected' : '';
    const isFire = z.dominant_hazard === 'INCENDIO';
    const score = isFire ? z.fire_peak : z.frost_peak;
    const scoreCls = isFire ? 'crimson' : 'sky';
    const subTag = STATE.filter === 'false_alarm'
      ? `${z.gfs_false_frost_hrs} h falsas descartadas`
      : `${Math.round(z.dem_m)} m · ${z.fire_spread_dir} ${z.wind_max_3km_ms.toFixed(0)} m/s`;
    return `
      <button type="button" class="zone-row${sel}" data-zone-id="${z.id}">
        <div>
          <div class="zr-name">${z.name}</div>
          <div class="zr-meta">${subTag}</div>
        </div>
        <div class="zr-bars">
          <div class="zr-bar-track"><div class="zr-bar-fill--fire" style="width:${clamp(z.fire_peak, 2, 100)}%"></div></div>
          <div class="zr-bar-track"><div class="zr-bar-fill--frost" style="width:${clamp(z.frost_peak, 2, 100)}%"></div></div>
        </div>
        <div class="zr-score ${scoreCls}">${score.toFixed(0)}</div>
      </button>
    `;
  }).join('');

  container.querySelectorAll('.zone-row').forEach((btn) => {
    btn.addEventListener('click', () => selectZone(btn.dataset.zoneId, true));
  });
}

function renderAuditTab(payload) {
  const cf = payload.counterfactual;
  document.getElementById('kpi-wind-omission').textContent = `${cf.wind8_omission_pct_gfs}%`;
  document.getElementById('kpi-wind-sub').textContent = `${cf.max_wind_3km_ms} vs ${cf.max_wind_gfs_ms} m/s`;
  document.getElementById('kpi-fire-omission').textContent = `${cf.fire_omission_pct_gfs}%`;
  document.getElementById('kpi-fire-sub').textContent = `${cf.fire_px_hours_3km} vs ${cf.fire_px_hours_gfs} px-h`;
  document.getElementById('kpi-false-alarms').textContent = cf.frost_false_alarms_eliminated.toLocaleString('en-US');
  document.getElementById('kpi-delta-t').textContent = `±${cf.max_abs_delta_t_c}°`;
  document.getElementById('kpi-delta-sub').textContent = `P95 ±${cf.p95_abs_delta_t_c} °C`;

  const listEl = document.getElementById('audit-blindspot-list');
  if (!listEl) return;
  const ranked = payload.zones
    .map((z) => ({
      z,
      fireGap: z.fire_peak - z.fire_peak_gfs,
      falseHrs: z.gfs_false_frost_hrs,
      mag: Math.max(z.fire_peak - z.fire_peak_gfs, z.gfs_false_frost_hrs * 2.5),
    }))
    .sort((a, b) => b.mag - a.mag)
    .slice(0, 6);

  listEl.innerHTML = ranked.map(({ z, fireGap, falseHrs }) => {
    const isFalse = falseHrs >= 6 && falseHrs * 2.5 > fireGap;
    const badge = isFalse
      ? `<span class="bs-delta sky">−${falseHrs} h</span>`
      : `<span class="bs-delta crimson">+${Math.max(0, fireGap).toFixed(0)} pts</span>`;
    const detail = isFalse
      ? `Mínima ${z.t_min_3km}° vs ${z.t_min_gfs}°C`
      : `Fuego ${z.fire_peak.toFixed(0)} vs ${z.fire_peak_gfs.toFixed(0)} · ${z.wind_max_3km_ms} m/s`;
    return `
      <button type="button" class="bs-row" data-zone-id="${z.id}">
        <div>
          <div class="bs-name">${z.name}</div>
          <div class="bs-detail">${detail}</div>
        </div>
        ${badge}
      </button>
    `;
  }).join('');

  listEl.querySelectorAll('.bs-row').forEach((btn) => {
    btn.addEventListener('click', () => {
      selectZone(btn.dataset.zoneId, true);
      setActiveTab('sectors');
    });
  });
}

function renderMatrixTable(payload) {
  const tbody = document.getElementById('matrix-tbody');
  if (!tbody) return;
  tbody.innerHTML = payload.zones.map((z) => {
    const sel = z.id === STATE.selectedZoneId ? ' class="selected"' : '';
    const fCls = z.fire_peak >= 60 ? 'crimson' : (z.fire_peak >= 40 ? 'gold' : '');
    const hCls = z.frost_peak >= 60 ? 'sky' : '';
    return `
      <tr data-zone-id="${z.id}"${sel}>
        <td><strong>${z.name}</strong></td>
        <td class="mono">${Math.round(z.dem_m).toLocaleString('en-US')} m</td>
        <td class="mono"><span class="${fCls}">${z.fire_peak.toFixed(1)}</span> / ${z.fire_peak_gfs.toFixed(1)}</td>
        <td class="mono">${z.wind_max_3km_ms.toFixed(1)} m/s ${z.fire_spread_dir}</td>
        <td class="mono ${hCls}">${z.frost_peak.toFixed(1)}</td>
        <td class="mono">${z.t_min_3km.toFixed(1)}° / ${z.t_min_gfs.toFixed(1)}°C</td>
        <td class="mono">${z.gfs_false_frost_hrs > 0 ? `${z.gfs_false_frost_hrs} h` : '—'}</td>
        <td class="mono">${z.nearest_base.name.replace('Estación ', '')} (${z.nearest_base.distance_km} km)</td>
      </tr>
    `;
  }).join('');

  tbody.querySelectorAll('tr').forEach((tr) => {
    tr.addEventListener('click', () => {
      selectZone(tr.dataset.zoneId, true);
      setActiveTab('sectors');
      scrollToTarget('#visor');
    });
  });
}

function selectZone(zoneId, flyCamera = false) {
  if (!STATE.payload) return;
  const z = STATE.payload.zones.find((item) => item.id === zoneId) || STATE.payload.zones[0];
  if (!z) return;
  STATE.selectedZoneId = z.id;

  const simTag = document.getElementById('sim-active-sector-tag');
  if (simTag) simTag.textContent = z.name.replace('PNH · ', '');

  document.getElementById('zd-name').textContent = z.name;
  document.getElementById('zd-elev').textContent = `${Math.round(z.dem_m).toLocaleString('en-US')} m`;
  document.getElementById('zd-meta').textContent = `${z.province} · ${z.sector_type}`;

  const fireEl = document.getElementById('zd-fire');
  fireEl.textContent = `${z.fire_peak.toFixed(1)}`;
  fireEl.className = `kq-v mono ${z.fire_peak >= 55 ? 'crimson' : (z.fire_peak >= 35 ? 'gold' : '')}`;
  document.getElementById('zd-fire-sub').textContent = `${z.fire_peak_lima} · global ${z.fire_peak_gfs.toFixed(0)}`;

  const frostEl = document.getElementById('zd-frost');
  frostEl.textContent = `${z.frost_peak.toFixed(1)}`;
  frostEl.className = `kq-v mono ${z.frost_peak >= 55 ? 'sky' : ''}`;
  document.getElementById('zd-frost-sub').textContent = `${z.frost_type.split(' ')[0]} · ${z.frost_peak_lima}`;

  document.getElementById('zd-tmin').textContent = `${z.t_min_3km.toFixed(1)}°C`;
  document.getElementById('zd-tmin-sub').textContent = `Global ${z.t_min_gfs.toFixed(1)}° · ST ${z.wc_min_3km.toFixed(1)}°`;

  document.getElementById('zd-wind').textContent = `${z.wind_max_3km_ms.toFixed(1)} m/s`;
  document.getElementById('zd-wind-sub').textContent = `${z.fire_spread_dir} · HR ${z.rh_min_3km.toFixed(0)}%`;

  document.getElementById('zd-base').textContent = `${z.nearest_base.name} (${z.nearest_base.distance_km} km)`;

  renderZoneCompareChart(z, STATE.payload);
  renderZoneList();
  renderMatrixTable(STATE.payload);

  if (twin3D) {
    twin3D.selectedZoneId = z.id;
    twin3D.updateField(STATE.payload, STATE.hourIdx, STATE.layer, STATE.source);
    if (flyCamera) twin3D.focusZone(z);
  }
}

function setHour(idx) {
  if (!STATE.payload) return;
  const n = STATE.payload.times.length;
  STATE.hourIdx = clamp(idx, 0, n - 1);

  const slider = document.getElementById('hour-slider');
  if (slider) {
    slider.max = String(n - 1);
    slider.value = String(STATE.hourIdx);
  }

  const t = STATE.payload.times[STATE.hourIdx];
  const s = STATE.payload.hourly_summary[STATE.hourIdx];

  document.getElementById('hud-lima-time').textContent = `${t.lima_label} PET`;
  const regEl = document.getElementById('hud-regime');
  const regShort = t.regime.includes('Incendios') ? 'TARDE SECA' : (t.regime.includes('Heladas') ? 'MADRUGADA' : 'TRANSICIÓN');
  regEl.textContent = regShort;
  regEl.className = `hud-regime ${t.regime.includes('Incendios') ? 'is-fire' : (t.regime.includes('Heladas') ? 'is-frost' : '')}`;

  document.getElementById('hud-spinup-warn').classList.toggle('hidden', !t.is_00utc_spinup);

  const statsEl = document.getElementById('timeline-stats');
  if (statsEl) {
    statsEl.innerHTML =
      `<span>T ${s.t_min_c.toFixed(1)}° / ${s.t_max_c.toFixed(1)}°</span>` +
      `<span>HR ${s.rh_min.toFixed(0)}%</span>` +
      `<span>V ${s.wind_max.toFixed(1)} m/s</span>`;
  }

  renderDualSparkline(STATE.payload);
  const selZone = STATE.payload.zones.find((z) => z.id === STATE.selectedZoneId);
  if (selZone) renderZoneCompareChart(selZone, STATE.payload);
  if (twin3D) twin3D.updateField(STATE.payload, STATE.hourIdx, STATE.layer, STATE.source);
}

// ── Simulador Interactivo 3D (+1h / +3h / +6h) ─────────────────────────────
function setSimPickingMode(enabled) {
  STATE.simPickingMode = Boolean(enabled);
  const btn = document.getElementById('btn-fire-sim-mode');
  const vp = document.getElementById('viewport-3d');
  const hint = document.getElementById('hud-sim-hint');
  if (btn) {
    btn.classList.toggle('is-active', STATE.simPickingMode);
    btn.setAttribute('aria-pressed', String(STATE.simPickingMode));
  }
  if (vp) vp.classList.toggle('is-sim-picking', STATE.simPickingMode);
  if (hint) hint.classList.toggle('hidden', !STATE.simPickingMode);
}

async function runWildfireSimulation(row, col, hourIdx) {
  try {
    const res = await fetch('/api/simulate-fire', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        row,
        col,
        hour_idx: hourIdx,
        mode: STATE.mode,
        hours: STATE.hours,
        start_date: STATE.mode === 'historical' ? STATE.startDate : null,
        end_date: STATE.mode === 'historical' ? STATE.endDate : null,
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const sim = await res.json();
    STATE.simulation = sim;
    setSimPickingMode(false);

    const h1m = sim.horizons.h1.model_3km.est_hectares.toLocaleString('en-US');
    const h1g = sim.horizons.h1.gfs_27km.est_hectares.toLocaleString('en-US');
    const h3m = sim.horizons.h3.model_3km.est_hectares.toLocaleString('en-US');
    const h3g = sim.horizons.h3.gfs_27km.est_hectares.toLocaleString('en-US');
    const h6m = sim.horizons.h6.model_3km.est_hectares.toLocaleString('en-US');
    const h6g = sim.horizons.h6.gfs_27km.est_hectares.toLocaleString('en-US');
    const baseName = sim.dispatch.base ? `${sim.dispatch.base.name} (${sim.dispatch.distance_km} km)` : 'COER Áncash';

    // Tarjeta compacta sobre visor 3D
    document.getElementById('sim-zone-name').textContent = `${sim.ignition.nearest_zone} (${sim.ignition.dem_m} m)`;
    document.getElementById('sim-ha-3km').textContent = `${h6m} ha`;
    document.getElementById('sim-ha-gfs').textContent = `${h6g} ha`;
    document.getElementById('sim-eta').textContent = `${sim.dispatch.eta_min} min`;
    document.getElementById('sim-dispatch-line').innerHTML =
      `<span class="sim-footer-row">Base: ${baseName}</span>` +
      `<span class="sim-footer-row">Rumbo ${sim.ignition.spread_dir} · ${sim.ignition.wind_ms} m/s</span>`;
    document.getElementById('sim-result-card').classList.remove('hidden');

    // Panel dedicado de Sección 2 · Simulador
    document.getElementById('sim-panel-empty')?.classList.add('hidden');
    document.getElementById('sim-panel-results')?.classList.remove('hidden');
    document.getElementById('sim-tab-place').textContent = sim.ignition.nearest_zone;
    document.getElementById('sim-tab-meta').textContent = `${sim.ignition.dem_m} m · Celda (${sim.ignition.row}, ${sim.ignition.col})`;
    document.getElementById('sim-h1-3km').textContent = `${h1m} ha`;
    document.getElementById('sim-h1-gfs').textContent = `${h1g} ha`;
    document.getElementById('sim-h3-3km').textContent = `${h3m} ha`;
    document.getElementById('sim-h3-gfs').textContent = `${h3g} ha`;
    document.getElementById('sim-h6-3km').textContent = `${h6m} ha`;
    document.getElementById('sim-h6-gfs').textContent = `${h6g} ha`;
    document.getElementById('sim-tab-dir').textContent = sim.ignition.spread_dir;
    document.getElementById('sim-tab-wind').textContent = `${sim.ignition.wind_ms} m/s`;
    document.getElementById('sim-tab-eta').textContent = `${sim.dispatch.eta_min} min`;
    document.getElementById('sim-tab-base').textContent = baseName;

    setActiveTab('simulator');

    if (twin3D) {
      twin3D.updateOverlays();
      twin3D.renderSimulationMarkers(sim);
    }
  } catch (err) {
    console.error('[KallpaCOER] Error en simulación:', err);
  }
}

function clearSimulation() {
  STATE.simulation = null;
  document.getElementById('sim-result-card')?.classList.add('hidden');
  document.getElementById('sim-panel-results')?.classList.add('hidden');
  document.getElementById('sim-panel-empty')?.classList.remove('hidden');
  if (twin3D) {
    twin3D.updateOverlays();
    twin3D.renderSimulationMarkers(null);
  }
}

// ── Carga de Pronóstico ─────────────────────────────────────────────────────
async function loadForecast(mode) {
  STATE.mode = mode;
  clearSimulation();
  const overlay = document.getElementById('loading-overlay');
  const sub = document.getElementById('loading-sub');
  if (overlay) overlay.classList.remove('hidden');
  if (sub) {
    sub.textContent = mode === 'historical'
      ? 'Cargando episodio 24–25 Jun 2024…'
      : 'Consultando Open-Meteo GFS…';
  }

  document.getElementById('btn-mode-live')?.classList.toggle('active', mode === 'live');
  document.getElementById('btn-mode-hist')?.classList.toggle('active', mode === 'historical');

  const params = new URLSearchParams({ mode, hours: String(STATE.hours) });
  if (mode === 'historical') {
    params.set('start_date', STATE.startDate);
    params.set('end_date', STATE.endDate);
  }

  const qStr = params.toString();
  const expTxt = document.getElementById('exp-txt');
  const expCsv = document.getElementById('exp-csv');
  const expGeo = document.getElementById('exp-geojson');
  if (expTxt) expTxt.href = `/api/bulletin?${qStr}`;
  if (expCsv) expCsv.href = `/api/export?format=csv&${qStr}`;
  if (expGeo) expGeo.href = `/api/export?format=geojson&${qStr}`;

  try {
    const res = await fetch(`/api/forecast?${qStr}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const payload = await res.json();
    STATE.payload = payload;

    const srcEl = document.getElementById('meta-gfs-source');
    if (srcEl) {
      const archShort = (payload.model.architecture || 'AndesResUNetFiLM').split(' ')[0];
      srcEl.textContent = `${payload.gfs_source || 'Open-Meteo GFS'} · ${archShort} (${payload.model.inference_24h_ms} ms)`;
    }
    const perEl = document.getElementById('meta-period');
    if (perEl) {
      perEl.textContent = `${payload.times[0].lima_label} → ${payload.times[payload.times.length - 1].lima_label}`;
    }

    if (!twin3D) {
      twin3D = new CordilleraTwin3D(
        document.getElementById('terrain-canvas'),
        document.getElementById('viewport-3d')
      );
      twin3D.animate();
    }
    twin3D.buildTerrain(payload.grid, payload.zones, payload.bases);
    twin3D.setTheme(STATE.theme);

    let bestHour = 0, bestScore = -1;
    payload.hourly_summary.forEach((s, i) => {
      const sc = Math.max(s.fire_p95, s.frost_p95);
      if (sc > bestScore) { bestScore = sc; bestHour = i; }
    });

    renderAuditTab(payload);
    renderMatrixTable(payload);
    updateLegend(STATE.layer, STATE.source);
    selectZone(payload.zones[0].id, false);
    setHour(bestHour);
  } catch (err) {
    console.error('[KallpaCOER] Error cargando pronóstico:', err);
    if (sub) sub.textContent = `Error: ${err.message}`;
  } finally {
    if (overlay) overlay.classList.add('hidden');
  }
}

// ── Asistente Operativo ─────────────────────────────────────────────────────
function appendCopilotMsg(role, text, tools = null, engine = null) {
  const log = document.getElementById('copilot-log');
  if (!log) return;
  const div = document.createElement('div');
  div.className = `cop-msg ${role === 'user' ? 'cop-user' : 'cop-assistant'}`;
  const p = document.createElement('p');
  p.textContent = text;
  div.appendChild(p);
  if (tools && tools.length) {
    const meta = document.createElement('div');
    meta.className = 'cop-tools';
    meta.textContent = `${engine || 'local'} · ${tools.join(', ')}`;
    div.appendChild(meta);
  }
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

async function askCopilot(question) {
  if (!question.trim()) return;
  appendCopilotMsg('user', question);
  try {
    const res = await fetch('/api/copilot', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question,
        mode: STATE.mode,
        hours: STATE.hours,
        start_date: STATE.mode === 'historical' ? STATE.startDate : null,
        end_date: STATE.mode === 'historical' ? STATE.endDate : null,
        selected_zone_id: STATE.selectedZoneId,
      }),
    });
    const data = await res.json();
    const engEl = document.getElementById('copilot-engine');
    if (engEl) engEl.textContent = (data.engine || 'LOCAL').toUpperCase();
    appendCopilotMsg('assistant', data.answer || 'Sin respuesta.', data.tools_used, data.engine);
  } catch (err) {
    appendCopilotMsg('assistant', `Error consultando asistente: ${err.message}`);
  }
}

// ── Smooth Scroll Lenis + Progreso ──────────────────────────────────────────
function scrollToTarget(selector) {
  const target = document.querySelector(selector);
  if (!target) return;
  if (lenis && !prefersReducedMotion) {
    lenis.scrollTo(target, { offset: -58, duration: 1.0, easing: LENIS_EASE });
  } else {
    target.scrollIntoView({ behavior: prefersReducedMotion ? 'auto' : 'smooth', block: 'start' });
  }
}

function initScroll() {
  const updateProgress = () => {
    const maxS = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
    const p = clamp01(window.scrollY / maxS);
    if (Math.abs(p - lastScrollProgress) > 0.001) {
      lastScrollProgress = p;
      document.documentElement.style.setProperty('--scroll-progress', p.toFixed(4));
    }
  };
  if (!prefersReducedMotion && typeof Lenis === 'function') {
    lenis = new Lenis({ lerp: 0.09, smoothWheel: true, wheelMultiplier: 0.92, autoRaf: false });
    lenis.on('scroll', updateProgress);
    const raf = (t) => { lenis.raf(t); requestAnimationFrame(raf); };
    requestAnimationFrame(raf);
  }
  window.addEventListener('scroll', updateProgress, { passive: true });
  document.querySelectorAll('[data-scroll-target]').forEach((el) => {
    el.addEventListener('click', (e) => {
      e.preventDefault();
      scrollToTarget(el.dataset.scrollTarget);
    });
  });
}

// ── Vinculación de Eventos ──────────────────────────────────────────────────
function bindUI() {
  document.getElementById('btn-mode-live')?.addEventListener('click', () => loadForecast('live'));
  document.getElementById('btn-mode-hist')?.addEventListener('click', () => loadForecast('historical'));
  document.getElementById('btn-theme-toggle')?.addEventListener('click', toggleThemeWithTransition);

  // Capas y comparador
  document.querySelectorAll('.layer-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      STATE.layer = btn.dataset.layer;
      document.querySelectorAll('.layer-btn').forEach((b) => b.classList.toggle('active', b === btn));
      updateLegend(STATE.layer, STATE.source);
      if (twin3D && STATE.payload) twin3D.updateField(STATE.payload, STATE.hourIdx, STATE.layer, STATE.source);
    });
  });

  document.querySelectorAll('.cmp-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      STATE.source = btn.dataset.source;
      document.querySelectorAll('.cmp-btn').forEach((b) => b.classList.toggle('active', b === btn));
      updateLegend(STATE.layer, STATE.source);
      if (twin3D && STATE.payload) twin3D.updateField(STATE.payload, STATE.hourIdx, STATE.layer, STATE.source);
    });
  });

  // 4 Secciones del panel
  document.querySelectorAll('.itab').forEach((btn) => {
    btn.addEventListener('click', () => setActiveTab(btn.dataset.tab));
  });

  // Buscador rápido de lugares
  document.getElementById('sector-search')?.addEventListener('input', (e) => {
    STATE.searchQuery = e.target.value.trim();
    renderZoneList();
  });

  // Simulador
  document.getElementById('btn-fire-sim-mode')?.addEventListener('click', () => {
    setSimPickingMode(!STATE.simPickingMode);
  });

  document.getElementById('btn-sim-selected')?.addEventListener('click', () => {
    if (!STATE.payload) return;
    const z = STATE.payload.zones.find((item) => item.id === STATE.selectedZoneId) || STATE.payload.zones[0];
    if (!z) return;
    setHour(z.fire_peak_hour_idx);
    runWildfireSimulation(z.row, z.col, z.fire_peak_hour_idx);
  });

  document.getElementById('btn-sim-clear')?.addEventListener('click', clearSimulation);
  document.getElementById('btn-sim-clear-tab')?.addEventListener('click', clearSimulation);

  // Filtros de lista
  document.querySelectorAll('.filter-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      STATE.filter = btn.dataset.filter;
      document.querySelectorAll('.filter-btn').forEach((b) => b.classList.toggle('active', b === btn));
      renderZoneList();
    });
  });

  // HUD 3D superior derecho
  document.getElementById('btn-toggle-wind')?.addEventListener('click', (e) => {
    STATE.showWind = !STATE.showWind;
    e.currentTarget.classList.toggle('active', STATE.showWind);
    if (twin3D) twin3D.setWindVisible(STATE.showWind);
  });

  document.getElementById('btn-toggle-pins')?.addEventListener('click', (e) => {
    STATE.showPins = !STATE.showPins;
    e.currentTarget.classList.toggle('active', STATE.showPins);
    if (twin3D) twin3D.setPinsVisible(STATE.showPins);
  });

  document.getElementById('btn-reset-cam')?.addEventListener('click', () => {
    if (twin3D) twin3D.resetCamera();
  });

  // Popover de Umbrales dinámicos
  const threshBtn = document.getElementById('btn-toggle-thresholds');
  const threshPop = document.getElementById('threshold-popover');
  threshBtn?.addEventListener('click', () => {
    const open = threshPop.classList.toggle('hidden') === false;
    threshBtn.classList.toggle('active', open);
    threshBtn.setAttribute('aria-expanded', String(open));
  });

  document.getElementById('chk-thresh-active')?.addEventListener('change', (e) => {
    STATE.threshHighlight = e.target.checked;
    if (twin3D) twin3D.updateOverlays();
  });

  document.getElementById('slider-frost-thresh')?.addEventListener('input', (e) => {
    STATE.frostThreshC = parseFloat(e.target.value);
    document.getElementById('val-frost-thresh').textContent = `≤ ${STATE.frostThreshC.toFixed(1)} °C`;
    STATE.threshHighlight = true;
    document.getElementById('chk-thresh-active').checked = true;
    if (twin3D) twin3D.updateOverlays();
  });

  document.getElementById('slider-wind-thresh')?.addEventListener('input', (e) => {
    STATE.windThreshMs = parseFloat(e.target.value);
    document.getElementById('val-wind-thresh').textContent = `≥ ${STATE.windThreshMs.toFixed(1)} m/s`;
    STATE.threshHighlight = true;
    document.getElementById('chk-thresh-active').checked = true;
    if (twin3D) twin3D.updateOverlays();
  });

  // Línea temporal 48 h
  document.getElementById('hour-slider')?.addEventListener('input', (e) => {
    setHour(parseInt(e.target.value, 10));
  });

  document.getElementById('btn-play')?.addEventListener('click', (e) => {
    STATE.playing = !STATE.playing;
    e.currentTarget.textContent = STATE.playing ? '❚❚' : '▶';
    if (STATE.playing) {
      STATE.playTimer = setInterval(() => {
        if (!STATE.payload) return;
        setHour((STATE.hourIdx + 1) % STATE.payload.times.length);
      }, 460);
    } else {
      clearInterval(STATE.playTimer);
    }
  });

  document.getElementById('btn-jump-fire')?.addEventListener('click', () => {
    if (!STATE.payload) return;
    let best = 0, val = -1;
    STATE.payload.hourly_summary.forEach((s, i) => {
      if (s.fire_p95 > val) { val = s.fire_p95; best = i; }
    });
    setHour(best);
  });

  document.getElementById('btn-jump-frost')?.addEventListener('click', () => {
    if (!STATE.payload) return;
    let best = 0, val = -1;
    STATE.payload.hourly_summary.forEach((s, i) => {
      if (s.frost_p95 > val) { val = s.frost_p95; best = i; }
    });
    setHour(best);
  });

  // Asistente
  document.querySelectorAll('.preset-btn').forEach((btn) => {
    btn.addEventListener('click', () => askCopilot(btn.dataset.q));
  });

  document.getElementById('copilot-form')?.addEventListener('submit', (e) => {
    e.preventDefault();
    const inp = document.getElementById('copilot-input');
    const q = inp.value.trim();
    if (!q) return;
    inp.value = '';
    askCopilot(q);
  });
}

// ── Arranque ────────────────────────────────────────────────────────────────
applyTheme(STATE.theme, false);
initScroll();
bindUI();
loadForecast('historical');
