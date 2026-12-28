import * as THREE from 'three';
import { resolveStagePalette } from './palettes';
import type { StageAudioSnapshot, StageEngineState } from './renderers';
import type { StageConfig } from './types';

// =========================================================================
// SHADER 1: Volumetric GLSL Fluid Solar Eclipse / 3 Energy Corona Portals
// Pure analytic fragment shader — zero polygon edges, silky domain-warped
// plasma corona around 3 dark cores (Big Center + 2 Smaller Wings) aligned
// cleanly to L/C/R screens at ANY ultra-wide aspect ratio.
// =========================================================================
const FULLSCREEN_QUAD_VERT = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const ECLIPSE_CORONA_FRAG = /* glsl */ `
  precision highp float;

  uniform vec2 uResolution;
  uniform float uTime;
  uniform float uBass;
  uniform float uMid;
  uniform float uHigh;
  uniform float uPunch;
  uniform float uAccentPulse;
  uniform float uDepth;
  uniform vec3 uPrimary;
  uniform vec3 uSecondary;
  uniform vec3 uAccent;

  // Normalized zone centers (x, y in 0..1) and minDim/height scale
  uniform vec3 uLeftZone;   // xy = center UV, z = base radius (in height units)
  uniform vec3 uCenterZone; // xy = center UV, z = base radius (in height units)
  uniform vec3 uRightZone;  // xy = center UV, z = base radius (in height units)

  // Up to 4 active ease-out shockwaves: x = progress (0..1), y = alpha
  uniform vec4 uWavesA;    // wave0.x, wave0.y, wave1.x, wave1.y
  uniform vec4 uWavesB;    // wave2.x, wave2.y, wave3.x, wave3.y
  uniform vec4 uWaveThick; // thickness multiplier per wave: 1.0 = THICK bass wave, 0.22 = THIN mid/high ripple

  varying vec2 vUv;

  float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
  }

  float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
  }

  float fbm(vec2 p) {
    float v = 0.0;
    float amp = 0.52;
    mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
    for (int i = 0; i < 4; i++) {
      v += amp * noise(p);
      p = rot * p * 2.02;
      amp *= 0.5;
    }
    return v;
  }

  vec3 renderEclipsePortal(
    vec2 uv,
    float aspect,
    vec2 centerUv,
    float baseR,
    vec3 colMain,
    vec3 colSub,
    float spinDir,
    float isHero
  ) {
    // Aspect-corrected vector from portal center (in height-normalized units)
    vec2 p = vec2((uv.x - centerUv.x) * aspect, uv.y - centerUv.y);
    float r = length(p);
    float ang = atan(p.y, p.x);

    // Clear Bass-vs-Other scale hierarchy:
    // - BASS punch swells eclipse boldly (+32% center, +25% wings)
    // - Mid/High accent only gives a delicate +4% micro-breath
    float radius = baseR * (1.0 + uPunch * (isHero > 0.5 ? 0.32 : 0.25) + uAccentPulse * 0.04 + pow(uBass, 1.8) * 0.05);

    // Seamless polar coordinates for swirling plasma fluid corona
    vec2 unitDir = p / max(r, 0.0001);
    float t = uTime * (0.42 + uBass * 0.22);
    vec2 warpIn = unitDir * 2.2 + vec2(cos(t * 0.6 * spinDir), sin(t * 0.55 * spinDir)) * 1.1;
    float q = fbm(warpIn * 1.45 - unitDir * (r * 3.2 - t * 1.2));
    float swirl = fbm(warpIn * 2.1 + vec2(q * 1.8, -q * 1.4) + vec2(t * 0.4 * spinDir, -t * 0.35));

    // Organic displaced distance around eclipse rim
    float rimNoise = (swirl - 0.5) * radius * (0.34 + uMid * 0.22 + uPunch * 0.16) * uDepth;
    float dRim = r - radius;
    float dCorona = dRim - rimNoise;

    // 1. Razor-smooth bright eclipse rim (outer halo + white-hot inner edge)
    float ringTight = exp(-abs(dRim) / max(0.004, radius * (0.048 + uPunch * 0.03)));
    float ringSoft = exp(-abs(dCorona) / max(0.015, radius * (0.24 + uBass * 0.14))) * smoothstep(-radius * 0.25, radius * 0.08, dRim);

    // 2. Swirling solar flare corona streaming outward from the eclipse
    float flareMask = smoothstep(-radius * 0.06, radius * 0.16, dRim) * exp(-max(0.0, dRim) / max(0.04, radius * (0.85 + uPunch * 0.45)));
    float fluidFlame = pow(clamp(swirl * 1.35, 0.0, 1.0), 1.8) * flareMask;

    // 3. Soft directional crescent highlight rotating smoothly around the rim
    float crescent = 0.55 + 0.45 * cos(ang - uTime * 0.55 * spinDir + q * 2.0);

    // 4. Deep dark eclipse core (keeps center clean & velvety for logo placement!)
    float coreMask = smoothstep(radius * 0.86, radius * 1.01, r);

    // 5. Subtle outer atmospheric mist
    float mist = exp(-r * r / max(0.02, radius * radius * (3.8 + uPunch * 1.6))) * (0.22 + uBass * 0.18) * uDepth;

    // Combine colors smoothly
    vec3 rimCol = mix(colMain, uAccent, clamp(uPunch * 0.55 + ringTight * 0.35, 0.0, 1.0));
    vec3 coronaCol = mix(colSub, colMain, clamp(swirl * 1.2, 0.0, 1.0));

    vec3 outCol = vec3(0.0);
    outCol += coronaCol * mist;
    outCol += coronaCol * fluidFlame * (1.25 + uBass * 0.65 + uPunch * 0.85) * crescent;
    outCol += rimCol * ringSoft * (0.9 + uPunch * 0.55) * crescent;
    outCol += mix(rimCol, vec3(1.0), 0.72) * ringTight * (1.15 + uPunch * 0.75);

    // Softly darken interior of the eclipse so the ring & logo pop dramatically
    outCol *= mix(0.14, 1.0, coreMask);
    // Add tiny velvety inner edge sheen
    float innerRim = exp(-pow((r - radius * 0.98) / max(0.005, radius * 0.045), 2.0));
    outCol += mix(colMain, vec3(1.0), 0.65) * innerRim * (0.65 + uPunch * 0.55);

    // 6. Analytic ease-out expanding shockwave rings: THICK on bass, RAZOR-THIN on mid/high
    float maxWaveSpan = radius * (isHero > 0.5 ? 2.65 : 2.3);
    vec2 waves[4];
    waves[0] = uWavesA.xy;
    waves[1] = uWavesA.zw;
    waves[2] = uWavesB.xy;
    waves[3] = uWavesB.zw;
    float thicks[4];
    thicks[0] = uWaveThick.x;
    thicks[1] = uWaveThick.y;
    thicks[2] = uWaveThick.z;
    thicks[3] = uWaveThick.w;
    for (int i = 0; i < 4; i++) {
      float prog = waves[i].x;
      float wAlpha = waves[i].y;
      float tMul = thicks[i];
      if (wAlpha > 0.01) {
        float eased = 1.0 - pow(1.0 - clamp(prog, 0.0, 1.0), 2.35);
        float wR = radius * 1.03 + eased * maxWaveSpan;
        float wDist = abs(r - wR);
        float wThick = radius * (0.068 * tMul * (1.0 - prog * 0.45) + 0.008 * tMul);
        float wGlow = exp(-wDist * wDist / max(0.00004, wThick * wThick * 2.5));
        float wCore = exp(-wDist * wDist / max(0.00001, wThick * wThick * 0.32));
        vec3 wCol = mix(tMul > 0.5 ? colMain : colSub, vec3(1.0), wCore * (tMul > 0.5 ? 0.65 : 0.25));
        outCol += wCol * (wGlow * (0.45 + tMul * 0.3) + wCore * (0.35 + tMul * 0.5)) * wAlpha * (isHero > 0.5 ? 1.0 : 0.78);
      }
    }

    return outCol;
  }

  void main() {
    float aspect = uResolution.x / max(1.0, uResolution.y);
    vec2 uv = vUv;

    vec3 col = vec3(0.0);

    // Subtle deep background silk glow
    vec2 centerP = vec2((uv.x - 0.5) * aspect, uv.y - 0.5);
    float bgGlow = exp(-dot(centerP, centerP) * 0.45) * (0.06 + uBass * 0.07) * uDepth;
    col += mix(uSecondary, uPrimary, 0.55) * bgGlow;

    // Render 3 distinct eclipse portals: Left Wing (smaller), Center Hero (big), Right Wing (smaller)
    col += renderEclipsePortal(uv, aspect, uLeftZone.xy, uLeftZone.z, uSecondary, uPrimary, -1.0, 0.0);
    col += renderEclipsePortal(uv, aspect, uCenterZone.xy, uCenterZone.z, uPrimary, uSecondary, 1.0, 1.0);
    col += renderEclipsePortal(uv, aspect, uRightZone.xy, uRightZone.z, uAccent, uPrimary, 1.0, 0.0);

    // Soft ACES-like filmic tone compression so bright additive neon never clips harshly
    col = col / (1.0 + col * 0.42);
    gl_FragColor = vec4(col, 1.0);
  }
`;

// =========================================================================
// SHADER 2: Soft Volumetric Aura Glow Plane (for Terrain Horizon Portal)
// =========================================================================
const AURA_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const AURA_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uColorA;
  uniform vec3 uColorB;
  uniform float uIntensity;
  varying vec2 vUv;

  void main() {
    float d = length(vUv - vec2(0.5)) * 2.0;
    if (d > 1.0) discard;
    float softCore = exp(-d * d * 4.2);
    float outerMist = pow(max(0.0, 1.0 - d), 2.4);
    vec3 col = mix(uColorB, uColorA, softCore);
    float alpha = (softCore * 0.55 + outerMist * 0.38) * uIntensity;
    gl_FragColor = vec4(col, alpha);
  }
`;

// =========================================================================
// SHADER 3: Silky Anti-Aliased Luminous Liquid Wave Terrain (Ultra-Wide Ready)
// =========================================================================
const TERRAIN_VERTEX_SHADER = /* glsl */ `
  uniform float uTime;
  uniform float uBass;
  uniform float uMid;
  uniform float uPunch;
  uniform float uDepth;
  varying float vHeight;
  varying vec2 vWorldXZ;
  varying float vDist;

  void main() {
    vec3 p = position;
    float scrollZ = p.y - uTime * 5.2;
    float centerValley = smoothstep(0.0, 0.28, abs(uv.x - 0.5));

    float swell1 = sin(p.x * 0.36 + uTime * 0.55) * cos(scrollZ * 0.34);
    float swell2 = sin(p.x * 0.82 - uTime * 0.95) * sin(scrollZ * 0.68);
    float bassRipple = sin(length(vec2(p.x * 0.26, p.y * 0.28)) - uTime * 4.2) * uPunch * 1.15;

    float h = (swell1 * 1.85 + swell2 * 0.65) * (0.3 + centerValley * 1.25) * (0.45 + uBass * 1.0 + uPunch * 0.62) * uDepth;
    h += bassRipple * (0.35 + centerValley * 0.65);
    p.z += h;

    vHeight = h;
    vWorldXZ = vec2(p.x, scrollZ);

    vec4 mvPos = modelViewMatrix * vec4(p, 1.0);
    vDist = -mvPos.z;
    gl_Position = projectionMatrix * mvPos;
  }
`;

const TERRAIN_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uPrimary;
  uniform vec3 uSecondary;
  uniform vec3 uAccent;
  uniform float uBass;
  uniform float uPunch;
  varying float vHeight;
  varying vec2 vWorldXZ;
  varying float vDist;

  void main() {
    float fog = smoothstep(52.0, 7.0, vDist) * smoothstep(2.5, 6.5, vDist);
    float peak = smoothstep(-0.8, 2.8, vHeight);

    vec2 gridCoord = vWorldXZ * 0.6;
    vec2 gDist = abs(fract(gridCoord - 0.5) - 0.5);
    float lineX = smoothstep(0.085, 0.012, gDist.x);
    float lineZ = smoothstep(0.085, 0.012, gDist.y);
    float gridGlow = max(lineX, lineZ);

    float contour = smoothstep(0.14, 0.02, abs(fract(vHeight * 0.75) - 0.5));

    vec3 surfaceTint = mix(uSecondary * 0.14, uPrimary * 0.24, peak);
    vec3 lineCol = mix(uSecondary, uPrimary, peak);
    lineCol = mix(lineCol, uAccent, smoothstep(1.3, 3.0, vHeight) * (0.65 + uPunch * 0.35));

    vec3 col = surfaceTint * (0.7 + uBass * 0.45)
      + lineCol * gridGlow * (0.78 + uPunch * 0.48)
      + mix(uPrimary, vec3(1.0), 0.35) * contour * (0.32 + uPunch * 0.36);

    float alpha = clamp((0.24 + gridGlow * 0.72 + contour * 0.28) * fog, 0.0, 1.0);
    gl_FragColor = vec4(col * fog, alpha);
  }
`;

interface EclipseWaveSlot {
  active: boolean;
  progress: number;
  alpha: number;
  thickness: number; // 1.0 = thick bass wave, 0.22 = thin mid/high ripple
  speed: number;
}

export class StageThreeEngine {
  private renderer: THREE.WebGLRenderer;
  private perspCamera: THREE.PerspectiveCamera;
  private orthoCamera: THREE.OrthographicCamera;
  private width = 1;
  private height = 1;
  private dpr = 1;
  private smoothCamZ = 12.2;

  // Scene 1: Volumetric Fluid Solar Eclipse Portals (GLSL Fullscreen Shader)
  private eclipseScene: THREE.Scene;
  private eclipseUniforms: Record<string, THREE.IUniform>;
  private eclipseWaves: EclipseWaveSlot[] = Array.from({ length: 4 }, () => ({
    active: false,
    progress: 0,
    alpha: 0,
    thickness: 1.0,
    speed: 0.72,
  }));
  private nextWaveIdx = 0;
  private lastKickSeen = 0;
  private lastAccentSeen = 0;

  // Scene 2: Silky 3D Wave Terrain + Volumetric Horizon Portal
  private terrainScene: THREE.Scene;
  private terrainUniforms: Record<string, THREE.IUniform>;
  private portalGroup: THREE.Group;
  private portalAuraMat: THREE.ShaderMaterial;
  private portalOuterMat: THREE.MeshBasicMaterial;
  private portalInnerMat: THREE.MeshBasicMaterial;

  constructor(canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
    this.renderer.setClearColor(0x000000, 1);
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.renderer.setPixelRatio(this.dpr);

    this.perspCamera = new THREE.PerspectiveCamera(48, 16 / 9, 0.1, 160);
    this.perspCamera.position.set(0, 2.1, 12.2);
    this.orthoCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

    // =========================================================
    // SCENE 1: VOLUMETRIC GLSL SOLAR ECLIPSE PORTALS
    // =========================================================
    this.eclipseScene = new THREE.Scene();
    this.eclipseUniforms = {
      uResolution: { value: new THREE.Vector2(1920, 1080) },
      uTime: { value: 0 },
      uBass: { value: 0 },
      uMid: { value: 0 },
      uHigh: { value: 0 },
      uPunch: { value: 0 },
      uAccentPulse: { value: 0 },
      uDepth: { value: 1 },
      uPrimary: { value: new THREE.Color('#00f0ff') },
      uSecondary: { value: new THREE.Color('#ff00e5') },
      uAccent: { value: new THREE.Color('#ffd600') },
      uLeftZone: { value: new THREE.Vector3(0.125, 0.5, 0.16) },
      uCenterZone: { value: new THREE.Vector3(0.5, 0.5, 0.27) },
      uRightZone: { value: new THREE.Vector3(0.875, 0.5, 0.16) },
      uWavesA: { value: new THREE.Vector4(0, 0, 0, 0) },
      uWavesB: { value: new THREE.Vector4(0, 0, 0, 0) },
      uWaveThick: { value: new THREE.Vector4(1, 1, 1, 1) },
    };

    const eclipseMat = new THREE.ShaderMaterial({
      uniforms: this.eclipseUniforms,
      vertexShader: FULLSCREEN_QUAD_VERT,
      fragmentShader: ECLIPSE_CORONA_FRAG,
      depthWrite: false,
      depthTest: false,
    });
    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), eclipseMat);
    this.eclipseScene.add(quad);

    // =========================================================
    // SCENE 2: SILKY 3D WAVE TERRAIN + VOLUMETRIC HORIZON PORTAL
    // =========================================================
    this.terrainScene = new THREE.Scene();
    this.terrainUniforms = {
      uTime: { value: 0 },
      uBass: { value: 0 },
      uMid: { value: 0 },
      uPunch: { value: 0 },
      uDepth: { value: 1 },
      uPrimary: { value: new THREE.Color('#00f0ff') },
      uSecondary: { value: new THREE.Color('#ff00e5') },
      uAccent: { value: new THREE.Color('#ffd600') },
    };

    // Extra-wide 128-unit plane so even 4:1 / 5:1 ultra-wide auditorium walls stay filled seamlessly
    const terrainGeo = new THREE.PlaneGeometry(128, 52, 160, 96);
    const terrainMat = new THREE.ShaderMaterial({
      uniforms: this.terrainUniforms,
      vertexShader: TERRAIN_VERTEX_SHADER,
      fragmentShader: TERRAIN_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const terrainMesh = new THREE.Mesh(terrainGeo, terrainMat);
    terrainMesh.rotation.x = -Math.PI * 0.45;
    terrainMesh.position.set(0, -3.1, -6.5);
    this.terrainScene.add(terrainMesh);

    this.portalGroup = new THREE.Group();
    this.portalGroup.position.set(0, 1.45, -18.5);

    this.portalAuraMat = new THREE.ShaderMaterial({
      uniforms: {
        uColorA: { value: new THREE.Color('#00f0ff') },
        uColorB: { value: new THREE.Color('#ff00e5') },
        uIntensity: { value: 0.78 },
      },
      vertexShader: AURA_VERTEX_SHADER,
      fragmentShader: AURA_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const portalAura = new THREE.Mesh(new THREE.PlaneGeometry(18, 18), this.portalAuraMat);
    portalAura.position.z = -0.5;
    this.portalGroup.add(portalAura);

    this.portalOuterMat = new THREE.MeshBasicMaterial({
      color: 0x00f0ff,
      transparent: true,
      opacity: 0.86,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.portalInnerMat = new THREE.MeshBasicMaterial({
      color: 0xff00e5,
      transparent: true,
      opacity: 0.48,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    const pRing1 = new THREE.Mesh(new THREE.TorusGeometry(4.7, 0.08, 20, 120), this.portalOuterMat);
    const pRing2 = new THREE.Mesh(new THREE.TorusGeometry(3.85, 0.045, 16, 100), this.portalInnerMat);
    const pRing3 = new THREE.Mesh(new THREE.TorusGeometry(5.45, 0.035, 16, 120), this.portalInnerMat);
    this.portalGroup.add(pRing1, pRing2, pRing3);
    this.terrainScene.add(this.portalGroup);
  }

  public resize(cssW: number, cssH: number) {
    const w = Math.max(1, Math.floor(cssW));
    const h = Math.max(1, Math.floor(cssH));
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.renderer.setPixelRatio(this.dpr);
    this.renderer.setSize(w, h, false);
    this.perspCamera.aspect = w / h;
    this.perspCamera.updateProjectionMatrix();
    this.eclipseUniforms.uResolution.value.set(w * this.dpr, h * this.dpr);
  }

  public render(
    dt: number,
    config: StageConfig,
    audio: StageAudioSnapshot,
    state: StageEngineState,
  ) {
    if (config.blackout) {
      this.renderer.clear();
      return;
    }

    const palette = resolveStagePalette(
      config.paletteId,
      config.customColors,
      audio.camelot,
      audio.transitionIntensity,
    );
    const reactivity = Math.max(0.3, Math.min(2.0, config.reactivity));
    const depth = Math.max(0.2, Math.min(1.8, config.depth));
    const bass = Math.min(1.4, state.smoothBass * reactivity);
    const mid = Math.min(1.4, state.smoothMid * reactivity);
    const high = Math.min(1.4, state.smoothHigh * reactivity);
    const punch = Math.min(1.4, state.bassPunch * reactivity);
    const frameScale = dt * 60;

    const primaryColor = new THREE.Color(palette.primary);
    const secondaryColor = new THREE.Color(palette.secondary);
    const accentColor = new THREE.Color(palette.accent);

    if (config.style === 'webgl_plasma_orb') {
      const aspect = this.width / Math.max(1, this.height);

      // Compute exact zone centers (WebGL UV y=0 is bottom, config y=0 is top)
      const lz = config.zones.left;
      const cz = config.zones.center;
      const rz = config.zones.right;

      const cMinDim = Math.min((cz.w / 100) * aspect, cz.h / 100);
      const lMinDim = Math.min((lz.w / 100) * aspect, lz.h / 100);
      const rMinDim = Math.min((rz.w / 100) * aspect, rz.h / 100);

      // Big Center Hero Eclipse + Smaller Left/Right Wing Eclipses
      const centerR = Math.max(0.08, cMinDim * 0.27);
      const wingR = Math.max(0.06, Math.min(lMinDim * 0.22, rMinDim * 0.22, centerR * 0.62));

      this.eclipseUniforms.uLeftZone.value.set(
        (lz.x + lz.w * 0.5) / 100,
        1.0 - (lz.y + lz.h * 0.5) / 100,
        wingR,
      );
      this.eclipseUniforms.uCenterZone.value.set(
        (cz.x + cz.w * 0.5) / 100,
        1.0 - (cz.y + cz.h * 0.5) / 100,
        centerR,
      );
      this.eclipseUniforms.uRightZone.value.set(
        (rz.x + rz.w * 0.5) / 100,
        1.0 - (rz.y + rz.h * 0.5) / 100,
        wingR,
      );

      // Trigger THICK bass shockwave on kick, or THIN delicate ripple on mid/high accent
      if (state.lastKickMs !== this.lastKickSeen && state.lastKickMs > 0) {
        this.lastKickSeen = state.lastKickMs;
        const slot = this.eclipseWaves[this.nextWaveIdx];
        this.nextWaveIdx = (this.nextWaveIdx + 1) % this.eclipseWaves.length;
        slot.active = true;
        slot.progress = 0;
        slot.alpha = 0.96;
        slot.thickness = 1.05;
        slot.speed = 0.72;
      } else if (state.lastAccentMs !== this.lastAccentSeen && state.lastAccentMs > 0) {
        this.lastAccentSeen = state.lastAccentMs;
        const slot = this.eclipseWaves[this.nextWaveIdx];
        this.nextWaveIdx = (this.nextWaveIdx + 1) % this.eclipseWaves.length;
        slot.active = true;
        slot.progress = 0;
        slot.alpha = 0.46;
        slot.thickness = 0.22;
        slot.speed = 0.58;
      }

      for (const w of this.eclipseWaves) {
        if (!w.active) continue;
        w.progress += dt * w.speed;
        const peak = w.thickness > 0.5 ? 0.96 : 0.46;
        w.alpha = Math.max(0, Math.pow(1 - Math.min(1, w.progress), 1.55) * peak);
        if (w.progress >= 1.0) {
          w.active = false;
          w.alpha = 0;
        }
      }

      this.eclipseUniforms.uWavesA.value.set(
        this.eclipseWaves[0].progress,
        this.eclipseWaves[0].alpha,
        this.eclipseWaves[1].progress,
        this.eclipseWaves[1].alpha,
      );
      this.eclipseUniforms.uWavesB.value.set(
        this.eclipseWaves[2].progress,
        this.eclipseWaves[2].alpha,
        this.eclipseWaves[3].progress,
        this.eclipseWaves[3].alpha,
      );
      this.eclipseUniforms.uWaveThick.value.set(
        this.eclipseWaves[0].thickness,
        this.eclipseWaves[1].thickness,
        this.eclipseWaves[2].thickness,
        this.eclipseWaves[3].thickness,
      );

      this.eclipseUniforms.uTime.value = state.phase;
      this.eclipseUniforms.uBass.value = bass;
      this.eclipseUniforms.uMid.value = mid;
      this.eclipseUniforms.uHigh.value = high;
      this.eclipseUniforms.uPunch.value = punch;
      this.eclipseUniforms.uAccentPulse.value = Math.min(1.2, state.accentPulse * reactivity);
      this.eclipseUniforms.uDepth.value = depth;
      this.eclipseUniforms.uPrimary.value.copy(primaryColor);
      this.eclipseUniforms.uSecondary.value.copy(secondaryColor);
      this.eclipseUniforms.uAccent.value.copy(accentColor);

      this.renderer.render(this.eclipseScene, this.orthoCamera);
    } else {
      // webgl_cyber_grid: Strong camera & portal zoom on BASS, calm steady glide on mid/high
      const accent = Math.min(1.2, state.accentPulse * reactivity);
      const targetCamZ = 12.2 - punch * 1.9 - accent * 0.18;
      this.smoothCamZ += (targetCamZ - this.smoothCamZ) * (1 - Math.pow(0.76, frameScale));

      this.perspCamera.position.set(
        Math.sin(state.phase * 0.22) * 0.95 * depth,
        2.15 + Math.sin(state.phase * 0.36) * 0.22 + punch * 0.48 + accent * 0.06,
        this.smoothCamZ,
      );
      this.perspCamera.lookAt(0, 0.35, -15);

      this.terrainUniforms.uTime.value = state.phase;
      this.terrainUniforms.uBass.value = bass;
      this.terrainUniforms.uMid.value = mid;
      this.terrainUniforms.uPunch.value = punch;
      this.terrainUniforms.uDepth.value = depth;
      this.terrainUniforms.uPrimary.value.copy(primaryColor);
      this.terrainUniforms.uSecondary.value.copy(secondaryColor);
      this.terrainUniforms.uAccent.value.copy(accentColor);

      this.portalAuraMat.uniforms.uColorA.value.copy(primaryColor);
      this.portalAuraMat.uniforms.uColorB.value.copy(secondaryColor);
      this.portalAuraMat.uniforms.uIntensity.value = 0.5 + punch * 0.58 + accent * 0.1;

      this.portalOuterMat.color.copy(primaryColor);
      this.portalInnerMat.color.copy(secondaryColor);
      const portalScale = 1 + punch * 0.34 + accent * 0.045 + Math.pow(bass, 1.8) * 0.05;
      this.portalGroup.scale.setScalar(portalScale);
      this.portalGroup.children[1].rotation.z += dt * (0.2 + bass * 0.4);
      this.portalGroup.children[2].rotation.z -= dt * (0.16 + mid * 0.3);

      this.renderer.render(this.terrainScene, this.perspCamera);
    }
  }

  public dispose() {
    this.renderer.dispose();
  }
}
