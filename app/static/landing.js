/**
 * KallpaCOER 3D — Coreografía Editorial, HUD Interactivo, Vuelo Libre y Modo Recorrido
 *
 * Conecta:
 *  - GET /api/landing-snapshot (datos reales pre-cacheados de la Cordillera Blanca 3 km vs GFS 27 km)
 *  - CordilleraExpedition3D (/static/landing_scene.js)
 *  - AndeanAmbientAudio (/static/ambient_audio.js)
 */

import Lenis from 'lenis';
import { CordilleraExpedition3D } from '/static/landing_scene.js?v=20261209a';
import { AndeanAmbientAudio } from '/static/ambient_audio.js?v=20261209a';

const CHAPTERS = [
  {
    idx: 0,
    num: '01 / 12',
    shortLabel: 'KallpaCOER',
    sectionLabel: 'ALBA · EXPEDICIÓN 3 KM',
    start: 0.0,
    end: 0.08,
    targetP: 0.0,
    defaultRes: '3 km · DEM',
  },
  {
    idx: 1,
    num: '02 / 12',
    shortLabel: 'Biomas',
    sectionLabel: 'BIOMAS · COSTA A NEVADOS',
    start: 0.08,
    end: 0.16,
    targetP: 0.12,
    defaultRes: '3 km · Biomas',
  },
  {
    idx: 2,
    num: '03 / 12',
    shortLabel: 'GFS 27 km',
    sectionLabel: 'PROBLEMÁTICA · GFS 27 KM',
    start: 0.16,
    end: 0.25,
    targetP: 0.205,
    defaultRes: '27 km · GFS',
  },
  {
    idx: 3,
    num: '04 / 12',
    shortLabel: 'Helada IHA',
    sectionLabel: 'NOCHE · HELADA REAL IHA',
    start: 0.25,
    end: 0.33,
    targetP: 0.29,
    defaultRes: '3 km · IHA',
  },
  {
    idx: 4,
    num: '05 / 12',
    shortLabel: 'Falsas Alarmas',
    sectionLabel: 'ALBA FRÍA · FALSAS ALARMAS',
    start: 0.33,
    end: 0.42,
    targetP: 0.375,
    defaultRes: '3 km · Valles',
  },
  {
    idx: 5,
    num: '06 / 12',
    shortLabel: 'Incendios IFIA',
    sectionLabel: 'TARDE SECA · INCENDIOS IFIA',
    start: 0.42,
    end: 0.50,
    targetP: 0.46,
    defaultRes: '3 km · IFIA',
  },
  {
    idx: 6,
    num: '07 / 12',
    shortLabel: 'Red FiLM',
    sectionLabel: 'MEDIODÍA · RED FiLM 3 KM',
    start: 0.50,
    end: 0.59,
    targetP: 0.545,
    defaultRes: '3 km · IA',
  },
  {
    idx: 7,
    num: '08 / 12',
    shortLabel: 'Física 3 km',
    sectionLabel: 'SOL ALTO · FÍSICA Y VIENTO',
    start: 0.59,
    end: 0.67,
    targetP: 0.63,
    defaultRes: '3 km · Viento',
  },
  {
    idx: 8,
    num: '09 / 12',
    shortLabel: '00 UTC',
    sectionLabel: 'CREPÚSCULO · SPIN-UP 00 UTC',
    start: 0.67,
    end: 0.75,
    targetP: 0.71,
    defaultRes: '3 km · 00Z Gate',
  },
  {
    idx: 9,
    num: '10 / 12',
    shortLabel: 'Simulador +6h',
    sectionLabel: 'OCASO · SIMULADOR +6 H',
    start: 0.75,
    end: 0.84,
    targetP: 0.795,
    defaultRes: '3 km · +6 h',
  },
  {
    idx: 10,
    num: '11 / 12',
    shortLabel: 'Red COER',
    sectionLabel: 'HORA AZUL · RED COER',
    start: 0.84,
    end: 0.92,
    targetP: 0.88,
    defaultRes: '3 km · COER',
  },
  {
    idx: 11,
    num: '12 / 12',
    shortLabel: 'Horizonte',
    sectionLabel: 'AMANECER · HORIZONTE ÁNCASH',
    start: 0.92,
    end: 1.01,
    targetP: 0.965,
    defaultRes: '3 km · IA',
  },
];

const CINEMA_DURATION_MS = 58000;
const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const EDITORIAL_EASE = (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t));

const dom = {
  preloader: document.getElementById('preloader'),
  preloaderCaption: document.getElementById('preloader-caption'),
  statusBanner: document.getElementById('status-banner'),
  scrollProgressBar: document.getElementById('scroll-progress-bar'),

  stageCanvas: document.getElementById('stage-canvas'),
  labelLayer: document.getElementById('label-layer'),

  hudBrandLink: document.getElementById('hud-brand-link'),
  btnFreeFlight: document.getElementById('btn-freeflight'),
  btnAudio: document.getElementById('btn-audio'),
  btnCinemaHud: document.getElementById('btn-cinema-hud'),

  heroOverlay: document.getElementById('hero-overlay'),
  btnCinemaHero: document.getElementById('btn-cinema-hero'),
  btnHeroDownscroll: document.getElementById('btn-hero-downscroll'),

  storyPanel: document.getElementById('story-panel'),
  storyIndex: document.getElementById('story-index'),
  storySectionLabel: document.getElementById('story-section-label'),
  storyChapters: Array.from(document.querySelectorAll('.story-chapter')),
  nextChapterBtns: Array.from(document.querySelectorAll('.btn-chapter-next')),
  btnPanelCollapse: document.getElementById('btn-panel-collapse'),
  btnPanelRestore: document.getElementById('btn-panel-restore'),

  btnResGfs: document.getElementById('btn-res-gfs'),
  btnResModel: document.getElementById('btn-res-model'),
  btnRepeatTour: document.getElementById('btn-repeat-tour'),
  heroTeamList: document.getElementById('hero-team-list'),

  railTicks: Array.from(document.querySelectorAll('.rail-tick')),

  kpiDeltaT: document.getElementById('kpi-delta-t'),
  kpiFrostMin: document.getElementById('kpi-frost-min'),
  kpiFireOmission: document.getElementById('kpi-fire-omission'),
  kpiFalseAlarms: document.getElementById('kpi-false-alarms'),
  kpiInferTime: document.getElementById('kpi-infer-time'),
  kpiBasesCount: document.getElementById('kpi-bases-count'),
  kpiWindVisible: document.getElementById('kpi-wind-visible'),
  kpiWeightsMb: document.getElementById('kpi-weights-mb'),

  telemAlt: document.getElementById('telem-alt'),
  telemRes: document.getElementById('telem-res'),
  telemTemp: document.getElementById('telem-temp'),
  telemWind: document.getElementById('telem-wind'),
  telemChapter: document.getElementById('telem-chapter'),

  btnFreeFlightExit: document.getElementById('btn-freeflight-exit'),

  cinemaChapterLabel: document.getElementById('cinema-chapter-label'),
  btnCinemaToggle: document.getElementById('btn-cinema-toggle'),
  cinemaSeek: document.getElementById('cinema-seek'),
  cinemaTime: document.getElementById('cinema-time'),
  btnCinemaAudio: document.getElementById('btn-cinema-audio'),
  btnCinemaExit: document.getElementById('btn-cinema-exit'),
};

const state = {
  scrollP: 0,
  chapterIdx: 0,
  renderedChapterIdx: -1,
  panelCollapsedByUser: false,
  resolutionOverride: null, // null | 'gfs27' | 'model3'
  freeFlight: false,
  cinemaActive: false,
  cinemaPaused: false,
  cinemaProgress: 0,
  cinemaAutoEnabledAudio: false,
  lastFrameTime: 0,
  programmaticScrollUntil: 0,
  savedScrollY: 0,
  snapshot: null,
  metrics: {
    tMin3km: -5.4,
    tMax3km: 21.8,
    tMinGfs: 1.8,
    tMaxGfs: 15.2,
    windMax3km: 11.4,
    windMaxGfs: 5.1,
  },
};

let scene = null;
let lenis = null;
const audio = new AndeanAmbientAudio();
let rafId = 0;

/* ==========================================================================
   Utilidades numéricas y lectura de grillas reales del snapshot
   ========================================================================== */
function clamp01(v) {
  return Math.max(0, Math.min(1, v));
}

function minMax2D(grid2d) {
  if (!Array.isArray(grid2d) || grid2d.length === 0) return null;
  let min = Infinity;
  let max = -Infinity;
  for (let r = 0; r < grid2d.length; r++) {
    const row = grid2d[r];
    if (!Array.isArray(row)) continue;
    for (let c = 0; c < row.length; c++) {
      const val = Number(row[c]);
      if (Number.isFinite(val)) {
        if (val < min) min = val;
        if (val > max) max = val;
      }
    }
  }
  return Number.isFinite(min) && Number.isFinite(max) ? { min, max } : null;
}

function maxWind2D(uGrid, vGrid) {
  if (!Array.isArray(uGrid) || !Array.isArray(vGrid)) return null;
  let maxW = 0;
  for (let r = 0; r < uGrid.length; r++) {
    const ur = uGrid[r];
    const vr = vGrid[r];
    if (!Array.isArray(ur) || !Array.isArray(vr)) continue;
    for (let c = 0; c < ur.length; c++) {
      const w = Math.hypot(Number(ur[c]) || 0, Number(vr[c]) || 0);
      if (w > maxW) maxW = w;
    }
  }
  return maxW > 0 ? maxW : null;
}

function formatTimeMMSS(seconds) {
  const s = Math.max(0, Math.round(seconds));
  const mm = String(Math.floor(s / 60)).padStart(2, '0');
  const ss = String(s % 60).padStart(2, '0');
  return `${mm}:${ss}`;
}

function getMaxScroll() {
  return Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
}

function getChapterIndexForProgress(p) {
  for (let i = CHAPTERS.length - 1; i >= 0; i--) {
    if (p >= CHAPTERS[i].start - 0.0001) return i;
  }
  return 0;
}

/* ==========================================================================
   Hidratación de KPIs, Equipo IAlaMichi y métricas base desde /api/landing-snapshot
   ========================================================================== */
function hydrateSnapshotUI(snapshot) {
  state.snapshot = snapshot;
  const cf = snapshot?.counterfactual || {};
  const model = snapshot?.model || {};
  const fire = snapshot?.fire_peak || {};
  const frost = snapshot?.frost_peak || {};

  // KPIs en vivo en capítulos 2–6
  if (dom.kpiDeltaT && Number.isFinite(Number(cf.max_abs_delta_t_c))) {
    dom.kpiDeltaT.textContent = `±${Number(cf.max_abs_delta_t_c).toFixed(1)} °C`;
  }

  if (dom.kpiFireOmission && Number.isFinite(Number(cf.fire_omission_pct_gfs))) {
    dom.kpiFireOmission.textContent = `${Number(cf.fire_omission_pct_gfs).toFixed(1)}%`;
  }

  if (dom.kpiFalseAlarms && Number.isFinite(Number(cf.frost_false_alarms_eliminated))) {
    dom.kpiFalseAlarms.textContent = Math.round(
      Number(cf.frost_false_alarms_eliminated)
    ).toLocaleString('en-US');
  }

  if (dom.kpiInferTime && Number.isFinite(Number(model.inference_24h_ms))) {
    const ms24 = Number(model.inference_24h_ms);
    if (ms24 > 0 && ms24 < 200) {
      dom.kpiInferTime.textContent = '< 0.2 s';
      dom.kpiInferTime.title = `${ms24.toFixed(1)} ms en CPU/GPU para 24 h`;
    } else if (ms24 >= 200) {
      dom.kpiInferTime.textContent = `${(ms24 / 1000).toFixed(2)} s`;
    }
  }

  if (dom.kpiBasesCount && Array.isArray(snapshot?.bases) && snapshot.bases.length > 0) {
    dom.kpiBasesCount.textContent = String(snapshot.bases.length);
  }

  if (dom.kpiWindVisible && Number.isFinite(Number(cf.wind8_omission_pct_gfs))) {
    const pct = Number(cf.wind8_omission_pct_gfs);
    if (pct > 0) {
      dom.kpiWindVisible.textContent = `${Math.round(pct)}%`;
    }
  }

  if (dom.kpiWeightsMb && Number.isFinite(Number(model.weights_mb)) && Number(model.weights_mb) > 0) {
    dom.kpiWeightsMb.textContent = `${Number(model.weights_mb).toFixed(2)} MB`;
    const specW = document.getElementById('spec-weights');
    if (specW) {
      const pCount = model.params ? `${Math.round(Number(model.params) / 1000)}k params` : '655k params';
      specW.textContent = `${pCount} · ${Number(model.weights_mb).toFixed(2)} MB`;
    }
  }

  // Equipo IAlaMichi en Sección 1 (Hero)
  if (dom.heroTeamList && Array.isArray(snapshot?.team?.members) && snapshot.team.members.length > 0) {
    dom.heroTeamList.replaceChildren();
    snapshot.team.members.forEach((memberName, idx) => {
      const li = document.createElement('li');
      li.className = 'hero-team-member';
      const strong = document.createElement('strong');
      strong.textContent = String(memberName);
      li.appendChild(strong);
      if (idx === 0) {
        const role = document.createElement('span');
        role.textContent = 'Líder';
        li.appendChild(role);
      }
      dom.heroTeamList.appendChild(li);
    });
  }

  // Métricas físicas reales para barra de telemetría inferior derecha
  const frostT3 = minMax2D(frost.t_3km);
  const fireT3 = minMax2D(fire.t_3km);
  const frostTGfs = minMax2D(frost.t_gfs);
  const fireTGfs = minMax2D(fire.t_gfs);

  const tMin3 = Number.isFinite(Number(frost.t_min_3km))
    ? Number(frost.t_min_3km)
    : frostT3?.min;
  const tMax3 = fireT3?.max;
  if (Number.isFinite(tMin3)) {
    state.metrics.tMin3km = tMin3;
    if (dom.kpiFrostMin) {
      dom.kpiFrostMin.textContent = `${tMin3.toFixed(1)} °C`;
    }
  }
  if (Number.isFinite(tMax3)) state.metrics.tMax3km = tMax3;

  if (frostTGfs) state.metrics.tMinGfs = frostTGfs.min;
  if (fireTGfs) state.metrics.tMaxGfs = fireTGfs.max;

  const w3 = Number.isFinite(Number(fire.wind_max_3km))
    ? Number(fire.wind_max_3km)
    : Number(cf.max_wind_3km_ms);
  if (Number.isFinite(w3) && w3 > 0) state.metrics.windMax3km = w3;

  const wGfs = Number.isFinite(Number(cf.max_wind_gfs_ms))
    ? Number(cf.max_wind_gfs_ms)
    : maxWind2D(fire.u_gfs, fire.v_gfs);
  if (Number.isFinite(wGfs) && wGfs > 0) state.metrics.windMaxGfs = wGfs;

  updateTelemetryStaticFields();
}

/* ==========================================================================
   Sincronización de Panel, Capítulos, Switch 3km/27km y Telemetría
   ========================================================================== */
function isStoryPanelCurrentlyVisible() {
  return state.chapterIdx >= 1 && !state.panelCollapsedByUser && !state.freeFlight;
}

function syncPanelVisibility() {
  const showPanel = isStoryPanelCurrentlyVisible();
  const showRestore = state.chapterIdx >= 1 && state.panelCollapsedByUser && !state.freeFlight;

  dom.storyPanel?.classList.toggle('is-visible', showPanel);
  dom.btnPanelRestore?.classList.toggle('is-visible', showRestore);
  document.body.classList.toggle('is-panel-collapsed', state.panelCollapsedByUser);

  if (scene && typeof scene.setPanelOpen === 'function') {
    scene.setPanelOpen(showPanel);
  }
}

function syncResolutionSwitchUI() {
  const effectiveMode = state.resolutionOverride === 'gfs27' ? 'gfs27' : 'model3';
  if (dom.btnResGfs) {
    const isGfs = effectiveMode === 'gfs27';
    dom.btnResGfs.classList.toggle('is-active', isGfs);
    dom.btnResGfs.setAttribute('aria-pressed', String(isGfs));
  }
  if (dom.btnResModel) {
    const isMod = effectiveMode === 'model3';
    dom.btnResModel.classList.toggle('is-active', isMod);
    dom.btnResModel.setAttribute('aria-pressed', String(isMod));
  }
}

function setResolutionOverride(mode) {
  state.resolutionOverride = mode;
  syncResolutionSwitchUI();
  if (scene && typeof scene.setResolutionOverride === 'function') {
    scene.setResolutionOverride(mode);
  }
  updateTelemetryStaticFields();
}

function updateTelemetryStaticFields() {
  const ch = CHAPTERS[state.chapterIdx] || CHAPTERS[0];
  const isGfsView =
    state.resolutionOverride === 'gfs27' ||
    (state.resolutionOverride === null && state.chapterIdx === 2);

  if (dom.telemChapter) {
    dom.telemChapter.textContent = ch.num;
  }

  if (dom.telemRes) {
    if (state.resolutionOverride === 'gfs27') {
      dom.telemRes.textContent = '27 km · GFS';
      dom.telemRes.className = 'telem-val';
    } else if (state.resolutionOverride === 'model3') {
      dom.telemRes.textContent = '3 km · IA';
      dom.telemRes.className = 'telem-val telem-val--gold';
    } else {
      dom.telemRes.textContent = ch.defaultRes;
      dom.telemRes.className =
        state.chapterIdx === 2 ? 'telem-val' : 'telem-val telem-val--gold';
    }
  }

  if (dom.telemTemp) {
    const tMin = isGfsView ? state.metrics.tMinGfs : state.metrics.tMin3km;
    const tMax = isGfsView ? state.metrics.tMaxGfs : state.metrics.tMax3km;
    dom.telemTemp.textContent = `${tMin.toFixed(1)}° / ${tMax.toFixed(1)}°C`;
    dom.telemTemp.className =
      state.chapterIdx === 3 || state.chapterIdx === 4 ? 'telem-val telem-val--frost' : 'telem-val';
  }

  if (dom.telemWind) {
    const wMax = isGfsView ? state.metrics.windMaxGfs : state.metrics.windMax3km;
    dom.telemWind.textContent = `${wMax.toFixed(1)} m/s`;
    dom.telemWind.className =
      !isGfsView && (state.chapterIdx === 5 || state.chapterIdx === 7 || state.chapterIdx === 9)
        ? 'telem-val telem-val--fire'
        : 'telem-val';
  }
}

function applyChapter(nextIdx) {
  if (nextIdx === state.renderedChapterIdx) {
    return;
  }

  const prevIdx = state.chapterIdx;
  state.chapterIdx = nextIdx;
  state.renderedChapterIdx = nextIdx;
  const ch = CHAPTERS[nextIdx];

  // Al salir del Capítulo 7 (Red FiLM 3 km), limpiamos el override manual para respetar la narrativa
  if (prevIdx === 6 && nextIdx !== 6 && state.resolutionOverride !== null) {
    setResolutionOverride(null);
  }

  // Encabezado del panel narrativo (Capítulos 2..6)
  if (nextIdx >= 1) {
    if (dom.storyIndex) dom.storyIndex.textContent = ch.num;
    if (dom.storySectionLabel) dom.storySectionLabel.textContent = ch.sectionLabel;
  }

  // Visibilidad de capítulo activo dentro del panel
  dom.storyChapters.forEach((article) => {
    const artIdx = Number(article.dataset.chapter);
    const active = artIdx === nextIdx;
    article.classList.toggle('is-active', active);
    article.setAttribute('aria-hidden', String(!active));
  });

  // Riel lateral derecho (6 ticks)
  dom.railTicks.forEach((tick) => {
    const tIdx = Number(tick.dataset.chapter);
    const active = tIdx === nextIdx;
    tick.classList.toggle('is-active', active);
    tick.setAttribute('aria-current', active ? 'step' : 'false');
  });

  // Sello de capítulo en barra superior de cine
  if (dom.cinemaChapterLabel) {
    dom.cinemaChapterLabel.textContent = `${ch.num} · ${ch.sectionLabel}`;
  }

  syncPanelVisibility();
  updateTelemetryStaticFields();
}

function getCurrentScrollProgress() {
  if (lenis && Number.isFinite(lenis.progress) && lenis.limit > 0) {
    return clamp01(lenis.progress);
  }
  return clamp01(window.scrollY / getMaxScroll());
}

function applyScrollProgress(p) {
  const clamped = clamp01(p);
  state.scrollP = clamped;

  // Variables CSS continuas y bidireccionales
  const rootStyle = document.documentElement.style;
  rootStyle.setProperty('--scroll-p', clamped.toFixed(5));

  // Hero fade/glide continuo entre 0.00 y 0.075 + indicador vertical 1px (> 2.5% scroll)
  const heroP = clamp01(clamped / 0.075);
  const cueOpacity = clamp01(1 - clamped / 0.025);
  rootStyle.setProperty('--hero-p', heroP.toFixed(4));
  rootStyle.setProperty('--cue-opacity', cueOpacity.toFixed(4));
  dom.heroOverlay?.classList.toggle('is-inert', heroP >= 0.96);

  document.body.classList.toggle('is-past-hero', clamped > 0.055);

  const nextIdx = getChapterIndexForProgress(clamped);
  applyChapter(nextIdx);

  // Coreografía bidireccional continua dentro de cada capítulo (downscroll y upscroll)
  if (nextIdx >= 1) {
    if (prefersReducedMotion) {
      rootStyle.setProperty('--chapter-focus', '1');
      rootStyle.setProperty('--chapter-drift', '0');
      rootStyle.setProperty('--svg-reveal', '1');
    } else {
      const ch = CHAPTERS[nextIdx];
      const span = Math.max(0.01, Math.min(1, ch.end) - ch.start);
      const localP = clamp01((clamped - ch.start) / span);
      const enterRamp = clamp01(localP / 0.14);
      const exitRamp = nextIdx === CHAPTERS.length - 1 ? 1 : clamp01((1 - localP) / 0.10);
      const focus = Math.min(enterRamp, exitRamp);
      const drift = (localP - 0.5) * 2;
      const svgReveal = clamp01(0.32 + enterRamp * 0.68);
      rootStyle.setProperty('--chapter-focus', focus.toFixed(4));
      rootStyle.setProperty('--chapter-drift', drift.toFixed(4));
      rootStyle.setProperty('--svg-reveal', svgReveal.toFixed(4));
    }
  }

  if (scene && typeof scene.setScrollProgress === 'function') {
    scene.setScrollProgress(clamped);
  }
}

function scrollToProgress(targetP, smooth = true) {
  const top = Math.round(clamp01(targetP) * getMaxScroll());
  state.programmaticScrollUntil = performance.now() + (smooth ? 1250 : 260);
  if (lenis) {
    if (smooth && !prefersReducedMotion) {
      lenis.scrollTo(top, {
        duration: 1.15,
        easing: EDITORIAL_EASE,
      });
    } else {
      lenis.scrollTo(top, { immediate: true, force: true });
    }
    return;
  }
  window.scrollTo({
    top,
    behavior: smooth && !prefersReducedMotion ? 'smooth' : 'instant',
  });
}

/* ==========================================================================
   Audio Ambiental Andino [M]
   ========================================================================== */
function syncAudioButtons(enabled) {
  if (dom.btnAudio) {
    dom.btnAudio.classList.toggle('is-active', enabled);
    dom.btnAudio.setAttribute('aria-pressed', String(enabled));
  }
  if (dom.btnCinemaAudio) {
    dom.btnCinemaAudio.textContent = enabled ? 'Audio: ON' : 'Audio: OFF';
    dom.btnCinemaAudio.setAttribute('aria-pressed', String(enabled));
  }
}

async function setAudioEnabled(next) {
  const active = await audio.setEnabled(next);
  syncAudioButtons(active);
  return active;
}

async function toggleAudio() {
  state.cinemaAutoEnabledAudio = false;
  const active = await audio.toggle();
  syncAudioButtons(active);
  return active;
}

/* ==========================================================================
   Modo Vuelo Libre [E]
   ========================================================================== */
function setFreeFlight(enabled) {
  const next = Boolean(enabled);
  if (next === state.freeFlight) return;

  if (next && state.cinemaActive) {
    exitCinema();
  }

  state.freeFlight = next;
  document.body.classList.toggle('is-freeflight', next);

  if (next) {
    state.savedScrollY = lenis ? lenis.scroll : window.scrollY;
    if (lenis) lenis.stop();
    document.body.classList.add('is-scroll-locked');
    scene?.setScrollVelocity?.(0);
  } else {
    document.body.classList.remove('is-scroll-locked');
    if (lenis) {
      lenis.start();
      lenis.scrollTo(state.savedScrollY, { immediate: true, force: true });
    } else {
      window.scrollTo({ top: state.savedScrollY, behavior: 'instant' });
    }
  }

  if (dom.btnFreeFlight) {
    dom.btnFreeFlight.classList.toggle('is-active', next);
    dom.btnFreeFlight.setAttribute('aria-pressed', String(next));
  }

  if (scene && typeof scene.setFreeFlight === 'function') {
    scene.setFreeFlight(next);
  }

  syncPanelVisibility();
}

/* ==========================================================================
   Modo Recorrido Cinematográfico (▶ Recorrido — 32 s)
   ========================================================================== */
function syncCinemaControlsUI() {
  if (dom.cinemaSeek) {
    dom.cinemaSeek.value = String(Math.round(state.cinemaProgress * 1000));
  }
  if (dom.cinemaTime) {
    const curSec = state.cinemaProgress * (CINEMA_DURATION_MS / 1000);
    const totSec = CINEMA_DURATION_MS / 1000;
    dom.cinemaTime.textContent = `${formatTimeMMSS(curSec)} / ${formatTimeMMSS(totSec)}`;
  }
  if (dom.btnCinemaToggle) {
    if (state.cinemaProgress >= 0.998) {
      dom.btnCinemaToggle.textContent = 'Repetir';
    } else {
      dom.btnCinemaToggle.textContent = state.cinemaPaused ? 'Reanudar' : 'Pausa';
    }
  }
  if (dom.btnCinemaHud) {
    dom.btnCinemaHud.classList.toggle('is-active', state.cinemaActive);
  }
}

function startCinema() {
  if (state.freeFlight) {
    setFreeFlight(false);
  }

  // Asegura panel narrativo visible para acompañar el documental
  if (state.panelCollapsedByUser) {
    state.panelCollapsedByUser = false;
  }

  state.cinemaActive = true;
  state.cinemaPaused = false;

  const currentP = getCurrentScrollProgress();
  if (Math.max(state.scrollP, currentP) > 0.90) {
    state.cinemaProgress = 0;
    scrollToProgress(0, false);
    applyScrollProgress(0);
  } else {
    // Cancela cualquier smooth-scroll en curso de Lenis para evitar carrera al iniciar Recorrido
    state.cinemaProgress = currentP;
    scrollToProgress(currentP, false);
    applyScrollProgress(currentP);
  }

  state.lastFrameTime = performance.now();
  document.body.classList.add('is-cinema');
  syncPanelVisibility();
  syncCinemaControlsUI();

  // Desbloquea y eleva suavemente el audio ambiental andino (gesto del usuario)
  const wasAudioAlreadyOn = audio.isEnabled();
  state.cinemaAutoEnabledAudio = !wasAudioAlreadyOn;
  if (!wasAudioAlreadyOn) {
    setAudioEnabled(true);
  }
}

function toggleCinemaPause() {
  if (!state.cinemaActive) return;
  if (state.cinemaProgress >= 0.998) {
    state.cinemaProgress = 0;
    scrollToProgress(0, false);
    applyScrollProgress(0);
    state.cinemaPaused = false;
  } else {
    state.cinemaPaused = !state.cinemaPaused;
  }
  state.lastFrameTime = performance.now();
  syncCinemaControlsUI();
}

function exitCinema(fadeAudioOut = state.cinemaAutoEnabledAudio) {
  if (!state.cinemaActive) return;
  const shouldFade = Boolean(fadeAudioOut);
  state.cinemaActive = false;
  state.cinemaPaused = false;
  state.cinemaAutoEnabledAudio = false;
  document.body.classList.remove('is-cinema');
  syncCinemaControlsUI();
  if (shouldFade && audio.isEnabled()) {
    setAudioEnabled(false);
  }
}

/* ==========================================================================
   Bucle principal único rAF (Lenis + escena 3D + telemetría + audio + cine)
   ========================================================================== */
function tick(now) {
  rafId = window.requestAnimationFrame(tick);

  if (document.hidden) {
    state.lastFrameTime = now;
    return;
  }

  const dt = state.lastFrameTime ? Math.min(80, now - state.lastFrameTime) : 16;
  state.lastFrameTime = now;

  // Actualiza inercia Lenis dentro del mismo ticker rAF unificado
  if (lenis && !state.freeFlight) {
    lenis.raf(now);
  }

  // Piloto automático del Recorrido cinematográfico
  if (state.cinemaActive && !state.cinemaPaused) {
    state.cinemaProgress = clamp01(state.cinemaProgress + dt / CINEMA_DURATION_MS);
    const targetTop = state.cinemaProgress * getMaxScroll();
    state.programmaticScrollUntil = now + 180;
    if (lenis) {
      lenis.scrollTo(targetTop, { immediate: true, force: true });
    } else {
      window.scrollTo({ top: targetTop, behavior: 'instant' });
    }
    applyScrollProgress(state.cinemaProgress);
    scene?.setScrollVelocity?.(0.85);

    if (state.cinemaProgress >= 1) {
      state.cinemaPaused = true;
    }
    syncCinemaControlsUI();
  } else if (!state.freeFlight) {
    const p = getCurrentScrollProgress();
    if (Math.abs(p - state.scrollP) > 0.00002) {
      applyScrollProgress(p);
      if (state.cinemaActive && state.cinemaPaused) {
        state.cinemaProgress = p;
        syncCinemaControlsUI();
      }
    }
    const vel = lenis && Number.isFinite(lenis.velocity) ? lenis.velocity : 0;
    scene?.setScrollVelocity?.(vel);
  } else {
    scene?.setScrollVelocity?.(0);
  }

  // Lectura de telemetría 3D + modulación del sintetizador andino
  let wind01 = 0.28;
  if (scene && typeof scene.getTelemetry === 'function') {
    const telem = scene.getTelemetry();
    if (telem && Number.isFinite(Number(telem.cameraAltM)) && dom.telemAlt) {
      const alt = Math.round(Number(telem.cameraAltM));
      dom.telemAlt.textContent = `${alt.toLocaleString('en-US')} m`;
    }
    if (telem && Number.isFinite(Number(telem.windIntensity01))) {
      wind01 = clamp01(Number(telem.windIntensity01));
    }
  }

  if (audio.isEnabled()) {
    audio.update(state.scrollP, wind01);
  }
}

/* ==========================================================================
   Eventos de usuario y teclado
   ========================================================================== */
function bindEvents() {
  // Scroll nativo / sincronización de respaldo
  window.addEventListener(
    'scroll',
    () => {
      if (state.freeFlight) return;
      const p = getCurrentScrollProgress();

      // Si el usuario hace scroll manual durante cine, pausar sin pelear con el scrollbar
      if (
        state.cinemaActive &&
        !state.cinemaPaused &&
        performance.now() > state.programmaticScrollUntil
      ) {
        state.cinemaPaused = true;
        state.cinemaProgress = p;
        syncCinemaControlsUI();
      } else if (state.cinemaActive && state.cinemaPaused) {
        state.cinemaProgress = p;
        syncCinemaControlsUI();
      }

      if (!lenis) {
        applyScrollProgress(p);
      }
    },
    { passive: true }
  );

  // Rueda manual durante piloto automático -> pausa inmediata y limpia
  window.addEventListener(
    'wheel',
    () => {
      if (state.cinemaActive && !state.cinemaPaused) {
        state.cinemaPaused = true;
        syncCinemaControlsUI();
      }
    },
    { passive: true }
  );

  // Indicador vertical Hero -> desciende al Capítulo 2 vía Lenis
  dom.btnHeroDownscroll?.addEventListener('click', () => {
    if (state.freeFlight) setFreeFlight(false);
    if (state.cinemaActive) exitCinema();
    scrollToProgress(CHAPTERS[1].targetP, true);
  });

  // Botones "↓ Siguiente" al pie de Capítulos 2–5 vía Lenis
  dom.nextChapterBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const nextIdx = Number(btn.dataset.nextChapter);
      const ch = CHAPTERS[nextIdx];
      if (!ch) return;
      if (state.freeFlight) setFreeFlight(false);
      if (state.cinemaActive) {
        state.cinemaProgress = ch.targetP;
        scrollToProgress(ch.targetP, false);
        applyScrollProgress(ch.targetP);
        syncCinemaControlsUI();
        return;
      }
      scrollToProgress(ch.targetP, true);
    });
  });

  // Marca superior vuelve suavemente al Hero
  dom.hudBrandLink?.addEventListener('click', (e) => {
    e.preventDefault();
    if (state.freeFlight) setFreeFlight(false);
    if (state.cinemaActive) exitCinema();
    scrollToProgress(0, true);
  });

  // Riel derecho de 6 capítulos
  dom.railTicks.forEach((tickBtn) => {
    tickBtn.addEventListener('click', () => {
      const idx = Number(tickBtn.dataset.chapter);
      const ch = CHAPTERS[idx];
      if (!ch) return;
      if (state.freeFlight) setFreeFlight(false);
      if (state.cinemaActive) {
        state.cinemaProgress = ch.targetP;
        scrollToProgress(ch.targetP, false);
        applyScrollProgress(ch.targetP);
        syncCinemaControlsUI();
        return;
      }
      scrollToProgress(ch.targetP, true);
    });
  });

  window.addEventListener(
    'resize',
    () => {
      lenis?.resize?.();
      if (!state.freeFlight) {
        applyScrollProgress(getCurrentScrollProgress());
      }
      syncPanelVisibility();
    },
    { passive: true }
  );

  // Colapsar / restaurar panel narrativo izquierdo
  dom.btnPanelCollapse?.addEventListener('click', () => {
    state.panelCollapsedByUser = true;
    syncPanelVisibility();
  });

  dom.btnPanelRestore?.addEventListener('click', () => {
    state.panelCollapsedByUser = false;
    syncPanelVisibility();
  });

  // Switch interactivo de resolución en Capítulo 4
  dom.btnResGfs?.addEventListener('click', () => setResolutionOverride('gfs27'));
  dom.btnResModel?.addEventListener('click', () => setResolutionOverride('model3'));

  // Botones de Recorrido Cinematográfico
  dom.btnCinemaHero?.addEventListener('click', () => startCinema());
  dom.btnCinemaHud?.addEventListener('click', () => {
    if (state.cinemaActive) {
      exitCinema();
    } else {
      startCinema();
    }
  });
  dom.btnCinemaToggle?.addEventListener('click', () => toggleCinemaPause());
  dom.btnCinemaAudio?.addEventListener('click', () => toggleAudio());
  dom.btnCinemaExit?.addEventListener('click', () => exitCinema());

  dom.cinemaSeek?.addEventListener('input', () => {
    const val = Number(dom.cinemaSeek.value) / 1000;
    state.cinemaProgress = clamp01(val);
    scrollToProgress(state.cinemaProgress, false);
    applyScrollProgress(state.cinemaProgress);
    syncCinemaControlsUI();
  });

  // Repetir recorrido desde Capítulo 6
  dom.btnRepeatTour?.addEventListener('click', () => {
    if (state.cinemaActive) exitCinema();
    scrollToProgress(0, true);
  });

  // Audio y Vuelo Libre en cabecera
  dom.btnAudio?.addEventListener('click', () => toggleAudio());
  dom.btnFreeFlight?.addEventListener('click', () => setFreeFlight(!state.freeFlight));
  dom.btnFreeFlightExit?.addEventListener('click', () => setFreeFlight(false));

  // Atajos de teclado editoriales
  window.addEventListener('keydown', (e) => {
    const tag = (e.target && e.target.tagName) || '';
    const isInput = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';

    if (e.key === 'Escape') {
      if (state.freeFlight) {
        e.preventDefault();
        setFreeFlight(false);
      } else if (state.cinemaActive) {
        e.preventDefault();
        exitCinema();
      }
      return;
    }

    if (isInput) return;

    if (e.key === 'e' || e.key === 'E') {
      e.preventDefault();
      setFreeFlight(!state.freeFlight);
    } else if (e.key === 'm' || e.key === 'M') {
      e.preventDefault();
      toggleAudio();
    } else if (e.code === 'Space' && state.cinemaActive) {
      e.preventDefault();
      toggleCinemaPause();
    }
  });

  window.addEventListener('beforeunload', () => {
    if (rafId) window.cancelAnimationFrame(rafId);
    if (lenis) {
      lenis.destroy();
      lenis = null;
    }
    if (scene && typeof scene.dispose === 'function') scene.dispose();
    audio.dispose();
  });
}

/* ==========================================================================
   Inicialización asíncrona
   ========================================================================== */
function initLenis() {
  if (prefersReducedMotion) return;
  try {
    lenis = new Lenis({
      lerp: 0.085,
      smoothWheel: true,
      wheelMultiplier: 0.92,
      autoRaf: false,
    });
  } catch (err) {
    console.warn('[KallpaCOER] Lenis no disponible, usando scroll nativo:', err);
    lenis = null;
  }
}

function hidePreloader() {
  if (!dom.preloader) return;
  dom.preloader.classList.add('is-hidden');
  dom.preloader.setAttribute('aria-hidden', 'true');
}

function showStatusBanner(message) {
  if (!dom.statusBanner) return;
  dom.statusBanner.textContent = message;
  dom.statusBanner.hidden = false;
}

async function boot() {
  initLenis();
  bindEvents();
  syncResolutionSwitchUI();
  syncAudioButtons(false);

  // Estado inicial de scroll (en caso de recarga en medio de la página)
  applyScrollProgress(getCurrentScrollProgress());

  try {
    if (dom.preloaderCaption) {
      dom.preloaderCaption.textContent = 'Cargando relieve SRTM y downscaling 3 km…';
    }

    const response = await fetch('/api/landing-snapshot', {
      headers: { Accept: 'application/json' },
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    const snapshot = await response.json();
    hydrateSnapshotUI(snapshot);

    if (dom.preloaderCaption) {
      dom.preloaderCaption.textContent = 'Construyendo Cordillera Blanca 3D…';
    }

    if (dom.stageCanvas && dom.labelLayer) {
      scene = new CordilleraExpedition3D(dom.stageCanvas, dom.labelLayer);
      await scene.init(snapshot);
      scene.setScrollProgress(state.scrollP);
      scene.setPanelOpen(isStoryPanelCurrentlyVisible());
    }
  } catch (err) {
    console.error('[KallpaCOER] Error iniciando escena 3D:', err);
    showStatusBanner(
      'Modo editorial activo: no se pudo cargar el relieve 3D en este navegador.'
    );
  } finally {
    // Pequeño respiro para asegurar primer frame WebGL pintado antes de desvanecer el telón
    window.requestAnimationFrame(() => {
      window.requestAnimationFrame(() => {
        hidePreloader();
      });
    });
    state.lastFrameTime = performance.now();
    rafId = window.requestAnimationFrame(tick);
  }
}

boot();
