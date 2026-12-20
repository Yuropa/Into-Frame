// Into Frame scene viewer: loads a scene bundle (docs/viewer/FORMAT.md) and plays its motion.
// Everything is in the bundle's GL frame (+Y up, right-handed); the camera starts where the
// photograph was taken and may walk a few metres from there.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { XRControllerModelFactory } from 'three/addons/webxr/XRControllerModelFactory.js';
import { SceneSound } from './sound.js';

const SCENES = { 'paris': 'Paris', 'shark-fin': 'Shark Fin', 'mount-rainier': 'Mount Rainier', 'iceland': 'Iceland', 'irises': 'Irises', 'impressionist-paris': 'Impressionist Paris', 'san-francisco': 'San Francisco', 'paris-test': 'Paris (test build)', 'shark-fin-test': 'Shark Fin (test build)', 'mount-rainier-test': 'Mount Rainier (test build)' };
// The animated water's shader, shared with scripts/render-scene.py --animate.
const WATER_GLSL = fetch(new URL('water.glsl', import.meta.url)).then((r) => (r.ok ? r.text() : null)).catch(() => null);
// The scene's shade and air (lighting.glsl), shared with render-scene.py and Unity.
const LIGHT_GLSL = fetch(new URL('lighting.glsl', import.meta.url)).then((r) => (r.ok ? r.text() : null)).catch(() => null);
// The terrain's detail (terrain.glsl), shared with render-scene.py and Unity.
const TERRAIN_GLSL = fetch(new URL('terrain.glsl', import.meta.url)).then((r) => (r.ok ? r.text() : null)).catch(() => null);
const params = new URLSearchParams(location.search);
const SHOT = params.get('shot') === '1';
const $ = (id) => document.getElementById(id);
if (params.get('ui') === '0') document.documentElement.classList.add('no-ui');
if (SHOT) {
  // Errors on the page itself, where a headless screenshot can show them.
  const log = (msg) => { const d = document.createElement('pre'); d.textContent = msg; d.style.cssText = 'position:fixed;left:8px;top:60px;z-index:50;color:#f88;font:11px monospace;white-space:pre-wrap;max-width:90vw'; document.body.appendChild(d); };
  window.addEventListener('error', (e) => log('error: ' + e.message));
  window.addEventListener('unhandledrejection', (e) => log('rejection: ' + (e.reason && e.reason.message || e.reason)));
  const ce = console.error.bind(console), cw = console.warn.bind(console);
  console.error = (...a) => { log('console.error: ' + a.join(' ')); ce(...a); };
  console.warn = (...a) => { log('console.warn: ' + a.join(' ')); cw(...a); };
  const cl = console.log.bind(console);
  console.log = (...a) => { log('log: ' + a.join(' ')); cl(...a); };
}

// ── renderer ────────────────────────────────────────────────────────────────
let renderer;
try {
  renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: SHOT, powerPreference: 'high-performance' });
} catch (e) {
  fail('This viewer needs WebGL, which this browser or device does not offer.', e);
  throw e;
}
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping;   // the photographed colours as photographed
renderer.shadowMap.enabled = false;
renderer.xr.enabled = true;
renderer.xr.setReferenceSpaceType('local-floor');
$('stage').appendChild(renderer.domElement);

// The camera rides on a rig: identity on the desktop; in VR the headset moves the camera
// inside the rig and the rig carries it to the capture point, its heading and height.
const rig = new THREE.Group();
rig.name = 'rig';

let quality = 'auto';   // auto | high | low
// Supersampling: the frame is drawn at renderScale x the display's pixels and filtered down.
// 'auto' raises it a step at a time (to 2x) while frames keep pace with the display and
// lowers it when they do not; 'high' draws at 2x; 'low' under 1x. Multisampling smooths
// the geometry's edges only; this samples the textures, the leaves' cutouts and the water's
// ripples more than once a pixel too. (Not in VR: the headset sets its own resolution.)
let renderScale = 1.0;
const SS = Number(params.get('ss')) || 0;           // test: a fixed render scale
function applySize() {
  const dpr = window.devicePixelRatio || 1;
  const base = quality === 'high' ? dpr : quality === 'low' ? Math.min(dpr, 0.75) : Math.min(dpr, 1.5);
  const scale = SS || (quality === 'high' ? 2.0 : quality === 'low' ? 1.0 : renderScale);
  renderer.setPixelRatio(Math.min(base * scale, 4.0));
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  if (camera) { camera.aspect = window.innerWidth / window.innerHeight; camera.updateProjectionMatrix(); }
}
const pace = { best: 1 / 60, sum: 0, n: 0, since: 0 };
function adaptScale(dt) {
  if (quality !== 'auto' || SS || SHOT || renderer.xr.isPresenting || document.hidden || dt <= 0) return;
  pace.best = Math.min(Math.max(pace.best * 1.0005, 1 / 240), dt);   // the display's frame interval, slowly forgotten
  pace.sum += dt; pace.n += 1; pace.since += dt;
  if (pace.since < 1.5) return;
  const avg = pace.sum / pace.n;
  pace.sum = 0; pace.n = 0; pace.since = 0;
  const was = renderScale;
  if (avg < pace.best * 1.12 && renderScale < 2.0) renderScale = Math.min(2.0, renderScale + 0.25);
  else if (avg > pace.best * 1.5 && renderScale > 1.0) renderScale = Math.max(1.0, renderScale - 0.25);
  if (renderScale !== was) applySize();
}

// Anisotropic filtering on every texture: the ground, the water and the far backdrops are
// all seen at grazing angles, where trilinear filtering alone blurs them to a mip level.
function sharpenTextures(root) {
  const top = renderer.capabilities.getMaxAnisotropy ? renderer.capabilities.getMaxAnisotropy() : 1;
  const a = quality === 'low' ? Math.min(top, 2) : top;
  root.traverse((o) => {
    const mats = o.material ? (Array.isArray(o.material) ? o.material : [o.material]) : [];
    for (const m of mats) {
      for (const k of ['map', 'emissiveMap', 'normalMap', 'aoMap', 'roughnessMap', 'metalnessMap', 'alphaMap']) {
        const t = m[k];
        if (t && t.isTexture && t.anisotropy !== a) { t.anisotropy = a; t.needsUpdate = true; }
      }
      if (m.uniforms) for (const u of Object.values(m.uniforms)) {
        const t = u && u.value;
        if (t && t.isTexture && t.generateMipmaps !== false && t.anisotropy !== a) { t.anisotropy = a; t.needsUpdate = true; }
      }
    }
  });
}

// ── shared animation uniforms ─────────────────────────────────────────────────
// The same names and formulas as scripts/render-scene.py --animate, so the web and the
// offline renders move alike.
const U = {
  animTime: { value: 0 },
  wind: { value: new THREE.Vector4(0, 1, 2, 25) },       // dir.x, dir.z, speed m/s, gust wavelength m
  flowPeriod: { value: 2.0 },
  surf: { value: new THREE.Vector2(3.0, 10.0) },          // wave speed m/s, period s
  // Up to four boats' wakes, one per column: (x, z, heading x, heading z), (length, beam, speed, on).
  boatA: { value: new THREE.Matrix4().set(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) },
  boatB: { value: new THREE.Matrix4().set(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) },
  sunL: { value: new THREE.Vector3(0, 1, 0) },            // toward the sun
  sunC: { value: new THREE.Vector3(1, 1, 1) },
  // The scene light (manifest.light, lighting.glsl): the shade's tone, the air (rgb, 1/e metres).
  ifTone: { value: new THREE.Vector3(1, 1, 1) },
  // The sky's colour overhead and at the horizon (linear; water.glsl's reflection).
  skyZen: { value: new THREE.Vector3(0.25, 0.35, 0.55) },
  skyHor: { value: new THREE.Vector3(0.6, 0.65, 0.7) },
  ifHaze: { value: new THREE.Vector4(0.8, 0.85, 0.9, 1e9) },
  // light.grade (lighting.glsl if_grade): the photograph's colours on what this viewer lights, by rows.
  ifGradeR: { value: new THREE.Vector3(1, 0, 0) },
  ifGradeG: { value: new THREE.Vector3(0, 1, 0) },
  ifGradeB: { value: new THREE.Vector3(0, 0, 1) },
  // light.lightMap: the ground's baked sun (r) and sky (g), top-down; rect x0, z0, 1/width, 1/depth.
  ifLightMap: { value: null },
  ifLmRect: { value: new THREE.Vector4(0, 0, 0, 0) },
};

// ── scene light ─────────────────────────────────────────────────────────────
// lighting.glsl as render-scene.py draws it: a lit surface's light times
// if_light_mod(tone, sun seen, sky seen, shadow map, photo) -- the first two baked on the
// terrain layers (their _LIGHT attribute), the shadow map this viewer's own sun shadow, fitted
// round the capture point -- and the air (if_haze) over what the renderer makes. three's own
// darkening of the direct light in shadow is replaced (render-scene drops pyrender's): the
// fitted light is mostly ambient, and in its shadows only the 1-30% sun share went.
const LIGHT = { glsl: null, chunks: false };
function patchLightChunks() {
  if (LIGHT.chunks || !LIGHT.glsl) return;
  const C = THREE.ShaderChunk;
  const begin = C.lights_fragment_begin;
  const at = begin.indexOf('directLight.color *= ( directLight.visible && receiveShadow ) ? getShadow( directionalShadowMap');
  if (at < 0) { console.warn('three changed: the scene shade is not drawn'); LIGHT.glsl = null; return; }
  const end = begin.indexOf(';', at) + 1;
  const line = begin.slice(at, end);
  // The map covers a box round the camera: what it says is faded out over the box's outer 8 % (as
  // render-scene does), or a shadow that runs past it would end in a straight line.
  const uv = (line.match(/v\w*ShadowCoord\[ i \]/) || [])[0];
  const fade = uv ? `\n{ vec2 ifE = ${uv}.xy / ${uv}.w; ifE = min(ifE, 1.0 - ifE); ifShadowLit = mix(1.0, ifShadowLit, clamp(min(ifE.x, ifE.y) / 0.04, 0.0, 1.0)); }` : '';
  C.lights_fragment_begin = 'float ifShadowLit = 1.0;\n' + begin.slice(0, at)
    + '\n#ifdef IF_LIGHT\n' + line.replace('directLight.color *=', 'ifShadowLit *=') + fade + '\n#else\n' + line + '\n#endif\n'
    + begin.slice(end);
  C.lights_fragment_end = C.lights_fragment_end + `
#ifdef IF_LIGHT
  {
#ifdef IF_LIGHT_ATTR
    vec3 ifL = vIfLight;
#elif defined(IF_LIGHT_MAP)
    vec3 ifL = vec3(1.0, 1.0, 0.0);
    {
      vec2 lq = (vIfWorld.xz - ifLmRect.xy) * ifLmRect.zw;
      if (all(greaterThan(lq, vec2(0.0))) && all(lessThan(lq, vec2(1.0)))) ifL = vec3(texture2D(ifLightMap, lq).rg, 0.0);
    }
#else
    vec3 ifL = vec3(1.0, 1.0, 0.0);
#endif
    vec3 ifM = mix(vec3(1.0), if_light_mod(ifTone, ifL.x, ifL.y, ifShadowLit, ifL.z), ifShade);
    reflectedLight.directDiffuse *= ifM; reflectedLight.indirectDiffuse *= ifM;
    reflectedLight.directSpecular *= ifM; reflectedLight.indirectSpecular *= ifM;
  }
#endif
`;
  LIGHT.chunks = true;
}

// A lit material drawn with the scene light. shade: how much of the shade it takes (0..1);
// hazed: the air drawn over it; attr: its geometry carries _LIGHT; water: the water's own
// colour (water.glsl) taken as it is, times the shade.
function lightMaterial(m, opt = {}) {
  if (!m || !LIGHT.glsl || !LIGHT.chunks || (m.userData && m.userData.ifLit)) return m;
  if (!(m.isMeshStandardMaterial || m.isMeshLambertMaterial || m.isMeshPhongMaterial)) return m;
  const prev = m.onBeforeCompile, prevKey = m.customProgramCacheKey;
  const shade = Number(opt.shade ?? 0), hazed = !!opt.hazed, attr = !!opt.attr, water = !!opt.water;
  const lmap = !attr && !!opt.lightmap && !!U.ifLightMap.value;
  m.userData.ifLit = true;
  m.onBeforeCompile = (sh, r) => {
    if (prev) prev.call(m, sh, r);
    sh.uniforms.ifTone = U.ifTone; sh.uniforms.ifHaze = U.ifHaze;
    sh.uniforms.ifGradeR = U.ifGradeR; sh.uniforms.ifGradeG = U.ifGradeG; sh.uniforms.ifGradeB = U.ifGradeB;
    sh.uniforms.ifShade = { value: shade }; sh.uniforms.ifHazed = { value: hazed ? 1 : 0 };
    if (attr) {
      sh.vertexShader = '#define IF_LIGHT_ATTR\nattribute vec3 _light;\nvarying vec3 vIfLight;\n'
        + sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\nvIfLight = _light;');
    }
    if (lmap) {
      sh.uniforms.ifLightMap = U.ifLightMap; sh.uniforms.ifLmRect = U.ifLmRect;
      sh.vertexShader = 'varying vec3 vIfWorld;\n' + sh.vertexShader.replace('#include <worldpos_vertex>',
        '#include <worldpos_vertex>\n{ vec4 ifW = vec4(transformed, 1.0);\n#ifdef USE_INSTANCING\nifW = instanceMatrix * ifW;\n#endif\nvIfWorld = (modelMatrix * ifW).xyz; }');
    }
    sh.fragmentShader = '#define IF_LIGHT\n' + (attr ? '#define IF_LIGHT_ATTR\nvarying vec3 vIfLight;\n' : '')
      + (lmap ? '#define IF_LIGHT_MAP\nvarying vec3 vIfWorld;\nuniform sampler2D ifLightMap;\nuniform vec4 ifLmRect;\n' : '')
      + 'uniform vec3 ifTone;\nuniform vec4 ifHaze;\nuniform float ifShade;\nuniform float ifHazed;\n'
      + 'uniform vec3 ifGradeR;\nuniform vec3 ifGradeG;\nuniform vec3 ifGradeB;\n' + LIGHT.glsl + '\n'
      + sh.fragmentShader.replace('#include <opaque_fragment>',
        (water ? 'outgoingLight = diffuseColor.rgb * mix(vec3(1.0), if_light_mod(ifTone, 1.0, 1.0, ifShadowLit, 0.0), ifShade);\n' : '')
        // the grade on every lit surface but the water, which render-scene draws as its own emission
        + (water ? '' : 'outgoingLight = if_grade(outgoingLight, ifGradeR, ifGradeG, ifGradeB, 1.0);\n')
        + 'if (ifHazed > 0.5) outgoingLight = if_haze(outgoingLight, length(vViewPosition), ifHaze);\n'
        + '#include <opaque_fragment>');
  };
  m.customProgramCacheKey = () => `${prevKey ? prevKey.call(m) : ''}|light${attr ? 'A' : ''}${water ? 'W' : ''}${lmap ? 'M' : ''}`;
  m.needsUpdate = true;
  return m;
}
const lightAll = (mat, opt) => (Array.isArray(mat) ? mat.map((x) => lightMaterial(x, opt)) : lightMaterial(mat, opt));

// ── terrain detail ──────────────────────────────────────────────────────────
// terrain.glsl as render-scene.py draws it: the base terrain's bake keeps each tiled layer's
// low frequencies and the detail texture (manifest.terrain.detail) brings the high ones back,
// hex-tiled and triplanar, weighted by the layers' blend weights (_DETAILW). mode 1: the base
// terrain (all of it); mode 2: an overlay textured from a photograph (the panorama layer),
// which takes it only where its own texels are magnified on screen.
function detailMaterial(m, mode, D) {
  if (!m || !D || !D.glsl || !D.tex || !m.isMeshStandardMaterial || (m.userData && m.userData.ifDetail)) return m;
  const prev = m.onBeforeCompile, prevKey = m.customProgramCacheKey;
  m.userData.ifDetail = true;
  m.onBeforeCompile = (sh, r) => {
    if (prev) prev.call(m, sh, r);
    sh.uniforms.tdMap = { value: D.tex };
    sh.uniforms.tdParams = { value: new THREE.Vector3(mode, D.period, D.gain) };
    sh.vertexShader = 'attribute vec4 _detailw;\nvarying vec3 vDetailW;\nvarying vec3 vTdPos;\n'
      + sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\nvDetailW = _detailw.xyz;\nvTdPos = (modelMatrix * vec4(transformed, 1.0)).xyz;');
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform sampler2D tdMap;\nuniform vec3 tdParams;\nvarying vec3 vDetailW;\nvarying vec3 vTdPos;\n'
               + 'vec3 terrain_detail_tex(vec2 uv, vec2 dx, vec2 dy) { return textureGrad(tdMap, uv, dx, dy).rgb; }\n' + D.glsl)
      .replace('#include <map_fragment>', `#include <map_fragment>
#ifdef USE_MAP
  {
    float tdAmt = tdParams.x > 1.5 ? terrain_detail_amount(vMapUv, vec2(textureSize(map, 0))) : 1.0;
    diffuseColor.rgb = terrain_detail(diffuseColor.rgb, vDetailW, vTdPos, cross(dFdx(vTdPos), dFdy(vTdPos)), tdAmt, tdParams.y, tdParams.z);
  }
#endif`);
  };
  m.customProgramCacheKey = () => `${prevKey ? prevKey.call(m) : ''}|td${mode}`;
  m.needsUpdate = true;
  return m;
}

let scene, camera, state = null, loadToken = 0;
const clock = new THREE.Clock();
let playing = true, motionOn = true, simTime = 0;

// ── loading ─────────────────────────────────────────────────────────────────
function progress(text, frac) {
  $('loading').hidden = false;
  $('loading-text').textContent = text;
  $('loading-fill').style.width = `${Math.round(100 * Math.max(0, Math.min(1, frac)))}%`;
}

function fail(msg, err) {
  console.error(msg, err || '');
  const box = $('error');
  box.innerHTML = '';
  const s = document.createElement('strong'); s.textContent = 'Could not show this scene. ';
  const p = document.createElement('span'); p.textContent = msg;
  box.append(s, p);
  box.hidden = false;
  $('loading').hidden = true;
  release();
}

async function fetchJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}

const gltfLoader = new GLTFLoader();
function loadGLB(url, onBytes) {
  return new Promise((resolve, reject) => {
    gltfLoader.load(url, (g) => resolve(g), (ev) => onBytes && onBytes(ev.loaded || 0), (e) => reject(new Error(`${url}: ${e?.message || e}`)));
  });
}

function loadTexture(url) {
  return new Promise((resolve, reject) => new THREE.TextureLoader().load(url, resolve, undefined, () => reject(new Error(`${url}: not found`))));
}

function disposeScene(s) {
  if (!s) return;
  s.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    const ms = Array.isArray(o.material) ? o.material : o.material ? [o.material] : [];
    for (const m of ms) {
      for (const k of ['map', 'emissiveMap', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'alphaMap']) if (m[k]) m[k].dispose();
      m.dispose();
    }
  });
}

async function loadScene(slug) {
  const token = ++loadToken;
  $('error').hidden = true;
  $('info').textContent = '';
  // A scene outside the published list still loads by its folder name (a local build under test).
  if (!slug || !/^[a-z0-9][a-z0-9-]*$/.test(slug)) slug = 'paris';
  const sceneName = SCENES[slug] || slug.replace(/-/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
  $('scene-pick').value = slug;
  document.title = `${sceneName} — Scene Viewer — Into Frame`;
  const base = `scenes/${slug}/`;
  progress(`Loading ${sceneName}…`, 0.02);
  let manifest;
  try {
    manifest = await fetchJSON(base + 'manifest.json');
  } catch (e) {
    fail(`The ${sceneName} scene has not been published yet (${e.message}).`, e);
    return;
  }
  if (token !== loadToken) return;
  const total = Math.max(1, Number(manifest.bytes) || 1);
  const done = new Map();
  const bump = (key) => (n) => { done.set(key, n); let s = 0; for (const v of done.values()) s += v; progress(`Loading ${manifest.name || sceneName}…`, 0.05 + 0.9 * s / total); };

  const s = new THREE.Scene();
  const st = { slug, manifest, base, sky: null, swayMaterials: [], movers: [], moverByIndex: [], terrain: [], start: null, grass: null };
  try {
    // Sky first: it is what most of the screen shows.
    st.sky = await buildSky(base + (manifest.sky?.image || 'sky.jpg'), manifest.sky || {}, base);
    s.add(st.sky);
    LIGHT.glsl = LIGHT.glsl || await LIGHT_GLSL;
    if (params.get('light') !== '0') patchLightChunks();     // test: light=0 draws without the scene light
    const lmInfo = manifest.light && manifest.light.lightMap;
    U.ifLightMap.value = null;
    if (lmInfo && lmInfo.image && Array.isArray(lmInfo.rect)) {
      try {
        const t = await loadTexture(base + lmInfo.image);
        t.colorSpace = THREE.NoColorSpace; t.generateMipmaps = false;
        t.minFilter = THREE.LinearFilter; t.magFilter = THREE.LinearFilter;
        t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping; t.flipY = false; t.needsUpdate = true;
        U.ifLightMap.value = t; U.ifLmRect.value.set(...lmInfo.rect);
      } catch (e) { console.warn(`light map: ${e.message}`); }
    }
    const td = manifest.terrain && manifest.terrain.detail;
    if (td && td.image) {
      try {
        const tex = await loadTexture(base + td.image);
        tex.flipY = false; tex.colorSpace = THREE.NoColorSpace;      // data, not colour (FORMAT.md)
        tex.wrapS = tex.wrapT = THREE.RepeatWrapping; tex.needsUpdate = true;
        st.detail = { tex, glsl: await TERRAIN_GLSL, period: Number(td.periodM) || 4.0, gain: Number(td.gain ?? 1.0) };
      } catch (e) { console.warn(`terrain detail: ${e.message}`); st.detail = null; }
    }
    const env = await loadGLB(base + (manifest.env || 'env.glb'), bump('env'));
    prepareEnv(env.scene, st);
    s.add(env.scene);
    if (manifest.water) {
      const water = await loadGLB(base + manifest.water, bump('water'));
      let wcone = null;
      if (manifest.waterCone && manifest.waterCone.image && Array.isArray(manifest.waterCone.rect)) {
        try {
          wcone = { tex: await loadTexture(base + manifest.waterCone.image), rect: manifest.waterCone.rect };
          wcone.tex.flipY = false;                      // the glTF convention, as the water's own map
          wcone.tex.colorSpace = THREE.SRGBColorSpace;
          wcone.tex.wrapS = wcone.tex.wrapT = THREE.ClampToEdgeWrapping;
        } catch (e) { console.warn(`water cone: ${e.message}`); wcone = null; }
      }
      prepareWater(water.scene, st, await WATER_GLSL, wcone);
      s.add(water.scene);
    }
    const instances = await fetchJSON(base + (manifest.instances || 'instances.json'));
    const keys = new Set([...Object.keys(instances.static || {}), ...(instances.movers || []).map((m) => m.key)]);
    const models = {};
    await Promise.all([...keys].map(async (key) => {
      const rel = manifest.models?.[key];
      if (!rel) { console.warn(`model ${key} missing from the manifest`); return; }
      try { models[key] = (await loadGLB(base + rel, bump(key))).scene; } catch (e) { console.warn(e.message); }
    }));
    if (token !== loadToken) return;
    placeStatic(s, models, instances.static || {}, st);
    placeMovers(s, models, instances.movers || [], st);
    if (manifest.grass && manifest.grass.file) {
      try { await addGrass(s, st, base, manifest.grass); } catch (e) { console.warn(`grass: ${e.message}`); }
      if (token !== loadToken) return;
    }
    addLights(s, manifest);
    sharpenTextures(s);
  } catch (e) {
    if (token === loadToken) fail(e.message, e);
    return;
  }
  if (token !== loadToken) { disposeScene(s); return; }

  disposeScene(scene);
  scene = s;
  state = st;
  scene.add(rig);
  xr.calibrate = true;
  setupMotion(manifest.motion || {});
  setupCamera(manifest.camera || {});
  simTime = 0;
  sound.setScene(base, manifest, st.moverByIndex).then((has) => { if (token === loadToken) $('btn-sound').hidden = !has; });
  $('loading').hidden = true;
  const m = manifest;
  $('info').textContent = [m.name || sceneName, m.round ? `round ${m.round}` : null, m.built ? `built ${String(m.built).slice(0, 10)}` : null].filter(Boolean).join(' · ');
  renderOnce();
  if (SHOT) {
    // Headless screenshots do not always composite a WebGL canvas: show its pixels as an
    // image on top, then let the page's load event fire.
    const w = params.get('walk');     // test: hold these keys for 3 s (e.g. walk=KeyW)
    if (w) { for (const k of w.split(',')) keys.add(k); for (let i = 0; i < 180; i++) walk(1 / 60); keys.clear();
             console.log(`walked to ${camera.position.toArray().map((v) => v.toFixed(2))}, ${Math.hypot(camera.position.x - state.start.pos.x, camera.position.z - state.start.pos.z).toFixed(2)} m out`); }
    const fly = params.get('fly');    // test: forward,right,up metres from the photo view, past the walk radius
    if (fly) { const [f = 0, r = 0, u = 0] = fly.split(',').map(Number);
               const fw = state.start.fwd.clone().setY(0).normalize(), rt = new THREE.Vector3().crossVectors(fw, new THREE.Vector3(0, 1, 0));
               camera.position.addScaledVector(fw, f).addScaledVector(rt, r); camera.position.y += u; }
    const hide = new Set((params.get('hide') || '').split(',').filter(Boolean));   // test: hide roles (or 'models')
    if (hide.size) scene.traverse((o) => { if (o.isMesh && o !== state.sky && hide.has(roleOf(o).role || 'models')) o.visible = false; });
    const lk = params.get('look');    // test: turn by yaw,pitch degrees from the photo view
    if (lk) { const [dy, dp] = lk.split(',').map(Number); look.yaw += THREE.MathUtils.degToRad(dy || 0);
              look.pitch += THREE.MathUtils.degToRad(dp || 0); applyLook(); }
    for (let i = 0; i < 3; i++) { simTime = Number(params.get('t') ?? 2.5); renderOnce(); }
    const img = new Image();
    img.onload = () => setTimeout(release, 50);
    img.src = renderer.domElement.toDataURL('image/png');
    img.style.cssText = 'position:fixed;inset:0;width:100%;height:100%;z-index:5;pointer-events:none';
    document.body.appendChild(img);
  }
}

// ── sky ─────────────────────────────────────────────────────────────────────
// A large sphere drawn behind everything; the equirect is looked up per pixel the way
// the offline renderer does (render_sky): in the server frame (x = -x_gl), longitude
// atan2(x, z) minus the sky's yaw, column (lon + pi) / 2pi, row (0.5 - lat / pi) from
// the top. The drift turns the yaw.
// sky.cone (optional): the photographed part of the sky at the photograph's resolution, a
// patch over the sky image's uv rect [u0, v0, u1, v1] (v from the top row), faded in over
// its outer degree.
async function buildSky(url, sky, base = '') {
  const tex = await loadTexture(url);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.generateMipmaps = false;
  tex.minFilter = THREE.LinearFilter;
  let cone = null;
  if (sky.cone && sky.cone.image && Array.isArray(sky.cone.rect)) {
    try {
      cone = await loadTexture(base + sky.cone.image);
      cone.colorSpace = THREE.SRGBColorSpace;
      cone.generateMipmaps = false;
      cone.minFilter = THREE.LinearFilter;
      cone.wrapS = cone.wrapT = THREE.ClampToEdgeWrapping;
    } catch (e) { console.warn(`sky cone: ${e.message}`); cone = null; }
  }
  const mat = new THREE.ShaderMaterial({
    uniforms: { map: { value: tex }, yaw: { value: THREE.MathUtils.degToRad(Number(sky.yawDeg) || 0) },
                drift: { value: THREE.MathUtils.degToRad(Number(sky.driftDegS) || 0) }, animTime: U.animTime,
                coneMap: { value: cone || tex }, coneOn: { value: cone ? 1.0 : 0.0 },
                coneRect: { value: new THREE.Vector4(...(cone ? sky.cone.rect : [0, 0, 1, 1])) } },
    vertexShader: `varying vec3 vDir; void main(){ vDir = position; vec4 p = projectionMatrix * modelViewMatrix * vec4(position,1.0); gl_Position = p.xyww; }`,
    fragmentShader: `
      uniform sampler2D map; uniform float yaw; uniform float drift; uniform float animTime; varying vec3 vDir;
      uniform sampler2D coneMap; uniform vec4 coneRect; uniform float coneOn;
      void main(){
        vec3 d = normalize(vDir); d.x = -d.x;
        float lon = atan(d.x, d.z) - yaw - drift * animTime;
        float lat = asin(clamp(d.y, -1.0, 1.0));
        vec2 uv = vec2(fract((lon + 3.14159265) / 6.2831853), 0.5 + lat / 3.14159265);
        gl_FragColor = texture2D(map, uv);
        if (coneOn > 0.5) {
          // The patch's uv (v from its top row); 1 a degree inside its edge, 0 at it.
          vec2 q = vec2((uv.x - coneRect.x) / (coneRect.z - coneRect.x), (1.0 - uv.y - coneRect.y) / (coneRect.w - coneRect.y));
          float e = min(min(q.x, 1.0 - q.x) * (coneRect.z - coneRect.x) * 360.0, min(q.y, 1.0 - q.y) * (coneRect.w - coneRect.y) * 180.0);
          if (e > 0.0) gl_FragColor = mix(gl_FragColor, texture2D(coneMap, vec2(q.x, 1.0 - q.y)), clamp(e, 0.0, 1.0));
        }
        #include <colorspace_fragment>
      }`,
    side: THREE.BackSide, depthWrite: false, depthTest: false,
  });
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(1, 48, 24), mat);
  mesh.renderOrder = -1000;
  mesh.frustumCulled = false;
  const at = new THREE.Vector3();
  mesh.onBeforeRender = (r, s, cam) => {
    mesh.position.copy(at.setFromMatrixPosition(cam.matrixWorld));
    mesh.scale.setScalar(Math.min(cam.far || 6000, 6000) * 0.5);
    mesh.updateMatrixWorld();
  };
  return mesh;
}

// ── environment ─────────────────────────────────────────────────────────────
function roleOf(o) {
  let n = o;
  while (n) { if (n.userData && n.userData.role) return n.userData; n = n.parent; }
  return {};
}

function unlitFrom(m, extra = {}) {
  const map = m.map || m.emissiveMap || null;
  if (map) map.colorSpace = THREE.SRGBColorSpace;
  return new THREE.MeshBasicMaterial({ map, color: map ? 0xffffff : (m.color || 0x888888), side: THREE.DoubleSide,
    alphaTest: m.alphaTest || 0, transparent: !!m.transparent, ...extra });
}

function prepareEnv(root, st) {
  root.traverse((o) => {
    if (!o.isMesh) return;
    const info = roleOf(o);
    const role = info.role || 'formation';
    const mat = o.material;
    if (role === 'terrainOverlay') {
      // Lit like the terrain under it unless the bundle says unlit, as render-scene and
      // Unity draw them (FORMAT.md): drawn unlit, the plate and the photographed ground
      // sat on a lit base, and the hand-over between them showed as a brightness step.
      const order = Number(info.overlayOrder) || 1;
      const blend = { vertexColors: !!o.geometry.attributes.color, transparent: true, depthWrite: false,
        polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -4 * order };
      if (info.unlit || !mat || !mat.isMeshStandardMaterial) o.material = unlitFrom(mat || {}, blend);
      else {
        if (mat.map) mat.map.colorSpace = THREE.SRGBColorSpace;
        Object.assign(mat, blend, { side: THREE.FrontSide });
        mat.needsUpdate = true;
        lightMaterial(mat, { shade: info.shade ?? 1, hazed: !!info.hazed, attr: !!o.geometry.attributes._light });
        if (info.detail && o.geometry.attributes._detailw) detailMaterial(mat, Number(info.detail), st.detail);
        o.receiveShadow = true;
      }
      o.renderOrder = order;
    } else if (info.unlit || role === 'backdrop' || role === 'treeline' || role === 'waterApron') {
      // The bundle's alphaCutoff (0.02, render-scene's cut) keeps a backdrop's soft lower edge.
      o.material = unlitFrom(mat, { alphaTest: role === 'waterApron' ? 0 : (mat && mat.alphaTest > 0 ? mat.alphaTest : 0.5) });
    } else if (mat) {
      mat.side = THREE.FrontSide;
      if (mat.map) mat.map.colorSpace = THREE.SRGBColorSpace;
      lightMaterial(mat, { shade: info.shade ?? 1, hazed: info.hazed ?? role === 'terrain', attr: !!o.geometry.attributes._light });
      if (info.detail && o.geometry.attributes._detailw) detailMaterial(mat, Number(info.detail), st.detail);
      o.receiveShadow = true;
      o.castShadow = false;     // the ground's own shadows are baked (_LIGHT); the map is the objects'
    }
    if (role === 'terrain') st.terrain.push(o);
    o.frustumCulled = role !== 'backdrop';
  });
}

// ── water ───────────────────────────────────────────────────────────────────
// water.glsl over the photographed water: the photograph stays put and a moving surface is
// laid over it (current-borne ripples, wind waves, the swell and its surf at sea, the boats'
// wakes); _CURRENT is the current (m/s, x z), _SHORE the distance to dry ground (m), _SWELL
// the swell (a front's arrival time from open water, s; the surf zone, 0..1).
// cone (optional, manifest.waterCone): the photographed cone of the water at the photograph's
// resolution, over the map's uv rect [u0, v0, u1, v1]; water_tex reads it for the fine
// detail (bias under 0.5), the map for the broad shapes, as FORMAT.md describes.
function prepareWater(root, st, glsl, cone = null) {
  root.traverse((o) => {
    if (!o.isMesh) return;
    const geo = o.geometry;
    const kind = roleOf(o).kind || (o.userData && o.userData.kind) || (st.manifest.motion?.water?.kind) || 'river';
    let m = unlitFrom(o.material, { side: THREE.DoubleSide });
    if (!glsl || !m.map) { o.material = m; return; }
    if (LIGHT.chunks) {
      // Lambert for the sun's shadow map only: water.glsl's colour is drawn as it is (as the
      // unlit material drew it), times the shade where something stands between it and the sun.
      m = new THREE.MeshLambertMaterial({ map: m.map, side: THREE.DoubleSide, alphaTest: m.alphaTest, transparent: m.transparent });
      o.receiveShadow = true;
    }
    const n = geo.attributes.position.count;
    if (!geo.attributes._shore) geo.setAttribute('_shore', new THREE.BufferAttribute(new Float32Array(n).fill(400), 1));
    if (!geo.attributes._current) geo.setAttribute('_current', new THREE.BufferAttribute(new Float32Array(2 * n), 2));
    if (!geo.attributes._swell) geo.setAttribute('_swell', new THREE.BufferAttribute(new Float32Array(2 * n), 2));
    m.onBeforeCompile = (sh) => {
      for (const k of ['animTime', 'wind', 'surf', 'boatA', 'boatB', 'sunL', 'sunC', 'skyZen', 'skyHor']) sh.uniforms[k] = U[k];
      sh.uniforms.coneMap = { value: cone ? cone.tex : m.map };
      sh.uniforms.coneRect = { value: new THREE.Vector4(...(cone ? cone.rect : [0, 0, 1, 1])) };
      sh.uniforms.coneOn = { value: cone ? 1.0 : 0.0 };
      sh.uniforms.isSea = { value: kind === 'sea' ? 1 : 0 };
      sh.vertexShader = sh.vertexShader
        .replace('#include <common>', '#include <common>\nattribute vec2 _current; attribute float _shore; attribute vec2 _swell; varying vec2 vCurrent; varying float vShore; varying vec2 vSwell; varying vec3 vWPos;')
        .replace('#include <begin_vertex>', '#include <begin_vertex>\nvCurrent = _current; vShore = _shore; vSwell = _swell; vWPos = (modelMatrix * vec4(transformed, 1.0)).xyz;');
      sh.fragmentShader = sh.fragmentShader
        .replace('#include <common>', '#include <common>\nuniform float animTime; uniform vec4 wind; uniform vec2 surf; uniform mat4 boatA; uniform mat4 boatB;\n'
                 + 'uniform vec3 sunL; uniform vec3 sunC; uniform vec3 skyZen; uniform vec3 skyHor; uniform float isSea; varying vec2 vCurrent; varying float vShore; varying vec2 vSwell; varying vec3 vWPos;')
        .replace('#include <map_pars_fragment>', '#include <map_pars_fragment>\n'
                 + 'uniform sampler2D coneMap; uniform vec4 coneRect; uniform float coneOn;\n'
                 + 'vec3 water_tex(vec2 uv, float bias) {\n'
                 + '  vec3 c = texture(map, uv, bias).rgb;\n'
                 + '  if (coneOn > 0.5 && bias < 0.5) {\n'
                 + '    vec2 q = (uv - coneRect.xy) / (coneRect.zw - coneRect.xy);\n'
                 + '    float e = min(min(q.x, 1.0 - q.x) * (coneRect.z - coneRect.x) * 360.0, min(q.y, 1.0 - q.y) * (coneRect.w - coneRect.y) * 180.0);\n'
                 + '    if (e > 0.0) c = mix(c, texture(coneMap, q, bias).rgb, clamp(e, 0.0, 1.0));\n'
                 + '  }\n'
                 + '  return c;\n'
                 + '}\n' + glsl)
        .replace('#include <map_fragment>', `
          #ifdef USE_MAP
            diffuseColor.rgb *= water_colour(vMapUv, vWPos, cameraPosition, vCurrent, vShore, vSwell, isSea, animTime,
                                             wind, surf, boatA, boatB, normalize(sunL), sunC, skyZen, skyHor);
          #endif`);
    };
    m.customProgramCacheKey = () => `water-${kind}-${cone ? 'cone' : 'plain'}`;
    o.material = m.isMeshLambertMaterial ? lightMaterial(m, { shade: roleOf(o).shade ?? 0.5, water: true }) : m;
  });
}

// ── objects ─────────────────────────────────────────────────────────────────
function fixObjectMaterial(m) {
  if (!m) return m;
  if (m.map) m.map.colorSpace = THREE.SRGBColorSpace;
  if (m.emissiveMap) m.emissiveMap.colorSpace = THREE.SRGBColorSpace;
  const cutout = m.alphaTest > 0 || m.transparent || (m.userData && m.userData.card);
  if (cutout) {
    // As render-scene draws cutouts: mipmapped, opaque wherever the filtered alpha is over
    // the bundle's cut (0.02), discarded under it. A far leaf or fir spray, its alpha
    // averaged down in the small mips, stays as full as it is near (at 0.5, or blended by
    // alpha to coverage, the distant firs were bare poles and the meadow's leaves thinned
    // out until the ground showed through them).
    m.alphaTest = m.alphaTest > 0 ? m.alphaTest : 0.02; m.alphaToCoverage = false; m.transparent = false; m.side = THREE.DoubleSide;
  }
  if (m.userData && m.userData.foliage && m.map && !m.userData.foliagePatched) {
    // Leaves as render-scene draws them (its 'vegetation' shader): the texture filtered and
    // mipmapped as stored (sRGB-encoded) and decoded after, as pyrender does -- decoded first,
    // a far crown's mix with the matte under its cut texels averaged in linear light and drew
    // pale and lime (Paris r5) -- and the sun's diffuse wrapped (half-Lambert), two-sided, with
    // no specular. Exposure Fit's gains were fitted on exactly that.
    m.map.colorSpace = THREE.NoColorSpace; m.map.needsUpdate = true;
    m.userData.foliagePatched = true; m.needsUpdate = true;
    m.onBeforeCompile = (sh) => foliageShader(sh);
    m.customProgramCacheKey = () => 'foliage';
  }
  return m;
}

function foliageShader(sh) {
  sh.fragmentShader = sh.fragmentShader
    .replace('#include <map_fragment>', `
      #ifdef USE_MAP
        vec4 fgTexel = texture2D(map, vMapUv);
        fgTexel.rgb = mix(fgTexel.rgb / 12.92, pow((fgTexel.rgb + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), fgTexel.rgb));
        diffuseColor *= fgTexel;
      #endif`)
    .replace('#include <lights_fragment_end>', `#include <lights_fragment_end>
      #if NUM_DIR_LIGHTS > 0
        reflectedLight.directDiffuse = diffuseColor.rgb * 0.96 * directionalLights[0].color
          * clamp(dot(normal, directionalLights[0].direction) * 0.5 + 0.5, 0.0, 1.0);
        reflectedLight.directSpecular = vec3(0.0);
      #endif`);
}

// Plants bend in the wind: the vertex shader's projection is replaced by one that pushes
// every vertex above the instance's origin downwind, as render-scene.py's mesh.vert.
function swayMaterial(m, sway) {
  const mm = m.clone();
  mm.userData.sway = sway;
  const foliage = !!(m.userData && m.userData.foliagePatched);
  mm.onBeforeCompile = (sh) => {
    if (foliage) foliageShader(sh);
    sh.uniforms.animTime = U.animTime; sh.uniforms.wind = U.wind;
    sh.uniforms.sway = { value: new THREE.Vector4(sway.amplitudeRad || 0.05, sway.frequencyHz || 0.5, Math.max(sway.heightM || 1, 0.05), sway.gustiness ?? 0.4) };
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nuniform float animTime; uniform vec4 wind; uniform vec4 sway;')
      .replace('#include <project_vertex>', `
        vec4 swLocal = vec4(transformed, 1.0);
        #ifdef USE_INSTANCING
          vec4 swWorld = modelMatrix * instanceMatrix * swLocal;
          vec4 swBase = modelMatrix * instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0);
        #else
          vec4 swWorld = modelMatrix * swLocal;
          vec4 swBase = modelMatrix * vec4(0.0, 0.0, 0.0, 1.0);
        #endif
        {
          float h = max(swWorld.y - swBase.y, 0.0);
          float tall = max(sway.z, 0.05);
          float f = clamp(h / tall, 0.0, 1.5);
          float s = dot(swBase.xz, wind.xy);
          float gust = 1.0 - sway.w + sway.w * (0.5 + 0.5 * sin(6.2831853 * (s - wind.z * animTime) / max(wind.w, 1.0)));
          float ph = fract(sin(dot(swBase.xz, vec2(12.9898, 78.233))) * 43758.5453) * 6.2831853;
          float osc = sin(6.2831853 * sway.y * animTime + ph);
          float bend = sway.x * gust * (0.45 + 0.55 * osc);
          vec2 off = wind.xy * bend * f * f * tall;
          // Leaves flutter across the wind on their own phases (as render-scene.py).
          float lp = fract(sin(dot(position.xz + position.yy, vec2(41.3, 289.1))) * 9871.0) * 6.2831853;
          float fl = sin(6.2831853 * sway.y * 3.1 * animTime + lp) * (0.6 + 0.4 * sin(6.2831853 * sway.y * 0.7 * animTime + lp * 1.7));
          off += vec2(-wind.y, wind.x) * sway.x * 0.22 * fl * gust * f * f * tall;
          swWorld.xz += off;
          swWorld.y -= 0.5 * dot(off, off) / max(h, 0.1);
        }
        vec4 mvPosition = viewMatrix * swWorld;
        gl_Position = projectionMatrix * mvPosition;`);
  };
  mm.customProgramCacheKey = () => `sway-${foliage ? 'f' : ''}-${sway.amplitudeRad}-${sway.frequencyHz}-${sway.heightM}`;
  return mm;
}

function meshesOf(root) {
  // Each mesh of a model with its transform relative to the model's root.
  root.updateMatrixWorld(true);
  const inv = new THREE.Matrix4().copy(root.matrixWorld).invert();
  const out = [];
  root.traverse((o) => { if (o.isMesh) out.push({ mesh: o, rel: new THREE.Matrix4().multiplyMatrices(inv, o.matrixWorld) }); });
  return out;
}

function placeStatic(s, models, statics, st) {
  const veg = st.manifest.motion?.vegetation || {};
  const gust = st.manifest.motion?.wind?.gustiness ?? 0.4;
  const tmp = new THREE.Matrix4();
  for (const [key, entry] of Object.entries(statics)) {
    const model = models[key];
    const mats = entry.matrices || [];
    if (!model || !mats.length) continue;
    const sway = entry.sway && veg[entry.sway] ? { ...veg[entry.sway], gustiness: gust } : null;
    for (const { mesh, rel } of meshesOf(model)) {
      let material = Array.isArray(mesh.material) ? mesh.material.map(fixObjectMaterial) : fixObjectMaterial(mesh.material);
      if (sway) material = Array.isArray(material) ? material.map((m) => swayMaterial(m, sway)) : swayMaterial(material, sway);
      material = lightAll(material, { shade: entry.shade ?? 0, hazed: entry.hazed ?? true, lightmap: entry.lightMapped ?? ((entry.shade ?? 0) > 0) });
      const im = new THREE.InstancedMesh(mesh.geometry, material, mats.length);
      im.castShadow = entry.castShadow !== false && !entry.billboard && !key.endsWith('_card');
      im.receiveShadow = (entry.shade ?? 0) > 0;
      for (let i = 0; i < mats.length; i++) {
        tmp.fromArray(mats[i]).multiply(rel);
        im.setMatrixAt(i, tmp);
      }
      im.instanceMatrix.needsUpdate = true;
      im.computeBoundingSphere();
      im.frustumCulled = true;
      im.name = key;
      s.add(im);
      if (sway) st.swayMaterials.push(material);
    }
  }
}

// ── grass ───────────────────────────────────────────────────────────────────
// The grass field (FORMAT.md, "grass.bin"): each tuft's root, height and colour as render-scene
// grows them; its blades drawn from one template per tuft size (a tuft within 10 m of the
// capture point has the field's full count of blades, one further out three, as render-scene),
// turned and scaled per tuft. Blades are coloured darker at the root (x0.6) to brighter at the
// tip (x1.3), lit as render-scene lights them, and bend in the wind as its sway shader bends
// them. The nearest tufts are drawn up to a triangle budget, the last ones shrinking into the
// ground so the edge of the drawn field does not show; in a headset the budget is lower and
// the near tufts have the far ones' three blades.
const GRASS_TRIS = { screen: /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent) ? 600000 : 3000000, xr: 500000 };

function grassTemplate(blades, seg, width, seed) {
  let r = seed >>> 0;
  const rnd = () => { r = (r * 1664525 + 1013904223) >>> 0; return r / 4294967296; };
  const P = [], C = [], B = [], N = [], I = [];
  for (let b = 0; b < blades; b++) {
    const a = rnd() * 2 * Math.PI;
    const fx = Math.cos(a), fz = Math.sin(a), sx = -fz, sz = fx;
    const rr = rnd() * 0.08;
    const rx = fx * rr, rz = fz * rr;
    const lean = 0.1 + 0.35 * rnd(), bh = 0.6 + 0.4 * rnd();
    const w = width / 0.4 * (0.7 + 0.6 * rnd());
    const b0 = P.length / 3;
    for (let k = 0; k <= seg; k++) {
      const t = k / seg;
      const cx = rx + fx * lean * t * t, cy = t * bh, cz = rz + fz * lean * t * t;
      const hw = 0.5 * w * (1 - 0.85 * t);
      const g = Math.pow(0.6 + 0.7 * t, 2.2);
      P.push(cx - sx * hw, cy, cz - sz * hw, cx + sx * hw, cy, cz + sz * hw);
      for (let j = 0; j < 2; j++) { C.push(g, g, g); B.push(rx, rz, t * bh, bh); N.push(0, 1, 0); }
    }
    for (let k = 0; k < seg; k++) {
      const i0 = b0 + 2 * k;
      I.push(i0, i0 + 2, i0 + 1, i0 + 1, i0 + 2, i0 + 3);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(C, 3));
  geo.setAttribute('blade', new THREE.Float32BufferAttribute(B, 4));
  geo.setIndex(I);
  return geo;
}

function grassMaterial(sway, fade) {
  const m = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.9, metalness: 0, side: THREE.DoubleSide });
  m.onBeforeCompile = (sh) => {
    sh.uniforms.animTime = U.animTime; sh.uniforms.wind = U.wind;
    sh.uniforms.sway = { value: new THREE.Vector4(sway ? sway.amplitudeRad || 0.18 : 0, sway ? sway.frequencyHz || 1.4 : 0, 0, sway ? sway.gustiness ?? 0.4 : 0) };
    sh.uniforms.grassFade = fade;
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nuniform float animTime; uniform vec4 wind; uniform vec4 sway; uniform vec4 grassFade; attribute vec4 blade;')
      .replace('#include <project_vertex>', `
        float gs = length(instanceMatrix[1].xyz);
        vec4 gRoot = modelMatrix * instanceMatrix * vec4(blade.x, 0.0, blade.y, 1.0);
        // The last tufts drawn shrink into the ground.
        float gFade = smoothstep(grassFade.w, grassFade.w * 0.8, distance(gRoot.xz, grassFade.xz));
        vec4 gWorld = modelMatrix * instanceMatrix * vec4(transformed, 1.0);
        gWorld.xyz = gRoot.xyz + (gWorld.xyz - gRoot.xyz) * gFade;
        {
          // render-scene.py's sway for a merged field of blades (sway_on 2): each blade
          // bends about its own root by its height above it over the blade's height.
          float h = blade.z * gs * gFade;
          float tall = max(blade.w * gs * gFade, 0.03);
          float f = clamp(h / tall, 0.0, 1.5);
          float s = dot(gRoot.xz, wind.xy);
          float gust = 1.0 - sway.w + sway.w * (0.5 + 0.5 * sin(6.2831853 * (s - wind.z * animTime) / max(wind.w, 1.0)));
          float ph = fract(sin(dot(gRoot.xz, vec2(12.9898, 78.233))) * 43758.5453) * 6.2831853;
          float osc = sin(6.2831853 * sway.y * animTime + ph);
          float bend = sway.x * gust * (0.45 + 0.55 * osc);
          vec2 off = wind.xy * bend * f * f * tall;
          float lp = fract(sin(dot(position.xz + position.yy, vec2(41.3, 289.1))) * 9871.0) * 6.2831853;
          float fl = sin(6.2831853 * sway.y * 3.1 * animTime + lp) * (0.6 + 0.4 * sin(6.2831853 * sway.y * 0.7 * animTime + lp * 1.7));
          off += vec2(-wind.y, wind.x) * sway.x * 0.22 * fl * gust * f * f * tall;
          gWorld.xz += off;
          gWorld.y -= 0.5 * dot(off, off) / max(h, 0.1);
        }
        vec4 mvPosition = viewMatrix * gWorld;
        gl_Position = projectionMatrix * mvPosition;`);
  };
  m.customProgramCacheKey = () => 'grass';
  return m;
}

async function addGrass(s, st, base, g) {
  const r = await fetch(base + g.file);
  if (!r.ok) throw new Error(`${g.file}: ${r.status}`);
  const buf = await r.arrayBuffer();
  const n = g.count | 0;
  const f = new Float32Array(buf, 0, 4 * n), c = new Uint8Array(buf, 16 * n, 4 * n);
  const veg = st.manifest.motion?.vegetation || {};
  const sway = g.sway && veg[g.sway] ? { ...veg[g.sway], gustiness: st.manifest.motion?.wind?.gustiness ?? 0.4 } : null;
  const cam = st.manifest.camera?.position || [0, 0, 0];
  const seg = g.segments || 4;
  const groups = [{ near: true, blades: g.bladesNear || 7 }, { near: false, blades: g.bladesFar || 3 }];
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0), col = new THREE.Color();
  st.grass = [];
  for (const grp of groups) {
    const idx = [];
    for (let i = 0; i < n; i++) if ((c[4 * i + 3] > 127) === grp.near) idx.push(i);
    if (!idx.length) continue;
    const fade = { value: new THREE.Vector4(cam[0], 0, cam[2], 1e6) };
    const geo = grassTemplate(grp.blades, seg, g.bladeWidthM || 0.012, grp.near ? 7 : 11);
    const low = grp.near ? grassTemplate(g.bladesFar || 3, seg, g.bladeWidthM || 0.012, 11) : geo;
    const im = new THREE.InstancedMesh(geo, lightMaterial(grassMaterial(sway, fade), { shade: 1, hazed: true, lightmap: true }), idx.length);
    im.receiveShadow = true;
    const dist = new Float32Array(idx.length);
    idx.forEach((i, k) => {
      const x = f[4 * i], y = f[4 * i + 1], z = f[4 * i + 2], h = Math.max(f[4 * i + 3], 0.04);
      q.setFromAxisAngle(up, ((Math.sin(i * 12.9898) * 43758.5453) % 1) * 2 * Math.PI);
      m4.compose(new THREE.Vector3(x, y, z), q, new THREE.Vector3(h, h, h));
      im.setMatrixAt(k, m4);
      // render-scene's tuft colour times its jitter (0.85..1.15), linear.
      const j = 0.85 + 0.3 * (((Math.sin(i * 78.233) * 43758.5453) % 1 + 1) % 1);
      im.setColorAt(k, col.setRGB(c[4 * i] / 255 * j, c[4 * i + 1] / 255 * j, c[4 * i + 2] / 255 * j, THREE.SRGBColorSpace));
      dist[k] = Math.hypot(x - cam[0], z - cam[2]);
    });
    im.instanceMatrix.needsUpdate = true;
    if (im.instanceColor) im.instanceColor.needsUpdate = true;
    im.computeBoundingSphere();
    im.frustumCulled = true;
    im.name = grp.near ? 'grass-near' : 'grass-far';
    s.add(im);
    st.grass.push({ im, dist, geo, low, tris: grp.blades * seg * 2, trisLow: (grp.near ? g.bladesFar || 3 : grp.blades) * seg * 2, fade, total: idx.length });
  }
  st.grassXR = null;
  grassBudget(st);
}

function grassBudget(st) {
  // The nearest tufts up to the budget, near ones first.
  const xrOn = renderer.xr.isPresenting;
  if (!st.grass || st.grassXR === xrOn) return;
  st.grassXR = xrOn;
  let left = xrOn ? GRASS_TRIS.xr : GRASS_TRIS.screen;
  for (const gm of st.grass) {
    gm.im.geometry = xrOn ? gm.low : gm.geo;
    const tris = xrOn ? gm.trisLow : gm.tris;
    const k = Math.max(0, Math.min(gm.total, Math.floor(left / tris)));
    left -= k * tris;
    gm.im.count = k;
    gm.im.visible = k > 0;
    // dist is sorted (the bundle's order); fade over the last fifth of the drawn radius.
    gm.fade.value.w = k >= gm.total ? 1e6 : Math.max(gm.dist[Math.max(k - 1, 0)], 1.0);
  }
}

function placeMovers(s, models, movers, st) {
  // FORMAT.md, "Movers": a pose from base (position, rotationDeg in three's 'YXZ' order,
  // scale, GL frame) and the motion, set every frame.
  for (const [index, mv] of movers.entries()) {
    const model = models[mv.key];
    if (!model) continue;
    const obj = model.clone(true);
    obj.traverse((o) => {
      if (!o.isMesh) return;
      o.material = Array.isArray(o.material) ? o.material.map(fixObjectMaterial) : fixObjectMaterial(o.material);
      o.material = lightAll(o.material, { shade: 0, hazed: true });
      o.castShadow = true;
    });
    const holder = new THREE.Group();
    holder.add(obj);
    const b = mv.base || {};
    const base = {
      pos: new THREE.Vector3().fromArray(b.position || [0, 0, 0]),
      rot: (b.rotationDeg || [0, 0, 0]).map((v) => THREE.MathUtils.degToRad(v)),
      scale: new THREE.Vector3().fromArray(b.scale || [1, 1, 1]),
    };
    holder.rotation.order = 'YXZ';
    holder.position.copy(base.pos);
    holder.rotation.set(base.rot[0], base.rot[1], base.rot[2]);
    holder.scale.copy(base.scale);
    s.add(holder);
    const motion = mv.motion || {};
    let path = null, cum = null;
    if (motion.type === 'floating_underway' && Array.isArray(motion.path) && motion.path.length >= 2) {
      path = motion.path.map(([x, z]) => new THREE.Vector2(x, z));
      cum = [0];
      for (let i = 1; i < path.length; i++) cum.push(cum[i - 1] + path[i].distanceTo(path[i - 1]));
    }
    st.movers.push({ holder, base, motion, path, cum });
    st.moverByIndex[index] = holder;      // the sounds name movers by their index in instances.json
  }
}

function poseMovers(t) {
  const A = U.boatA.value.elements, B = U.boatB.value.elements;
  A.fill(0); B.fill(0);
  let wakes = 0;
  for (const mv of state.movers) {
    const { motion, base, holder } = mv;
    let x = base.pos.x, z = base.pos.z, yaw = base.rot[1];
    if (mv.path) {
      // The course is sailed once, then again after a pause (the boat out of sight).
      const L = mv.cum[mv.cum.length - 1];
      const sp = motion.speedMs || 2;
      const lap = L / sp + 20;
      const d = Math.min(sp * (t % lap), L);
      holder.visible = d < L;
      let i = 0;
      while (i < mv.cum.length - 2 && mv.cum[i + 1] < d) i++;
      const seg = Math.max(mv.cum[i + 1] - mv.cum[i], 1e-6);
      const f = (d - mv.cum[i]) / seg;
      const a = mv.path[i], c = mv.path[i + 1];
      x = a.x + f * (c.x - a.x);
      z = a.y + f * (c.y - a.y);
      yaw = Math.atan2(c.x - a.x, c.y - a.y) + THREE.MathUtils.degToRad(motion.yawOffsetDeg || 0);
      if (holder.visible && wakes < 4) {
        const hl = Math.hypot(c.x - a.x, c.y - a.y) || 1;
        const k = 4 * wakes;      // Matrix4.elements is a plain array, column-major
        A[k] = x; A[k + 1] = z; A[k + 2] = (c.x - a.x) / hl; A[k + 3] = (c.y - a.y) / hl;
        B[k] = motion.lengthM || 10; B[k + 1] = motion.beamM || 3; B[k + 2] = sp; B[k + 3] = 1;
        wakes++;
      }
    }
    const bob = motion.bob || {};
    const w = 2 * Math.PI / Math.max(bob.periodS || 3, 0.5);
    const ph = bob.phase || 0;
    holder.position.set(x, base.pos.y + (bob.heaveM || 0) * Math.sin(w * t + ph), z);
    holder.rotation.set(
      base.rot[0] + THREE.MathUtils.degToRad(bob.pitchDeg || 0) * Math.sin(0.8 * w * t + ph + 0.4),
      yaw,
      base.rot[2] + THREE.MathUtils.degToRad(bob.rollDeg || 0) * Math.sin(w * t + ph + 1.3));
  }
}

function addLights(s, manifest) {
  // As render-scene.py lights it (FORMAT.md, "light"): a directional sun in pyrender's
  // units, which are three's (both divide Lambert by pi), and a flat ambient that pyrender
  // adds undivided -- three's ambient is divided by pi, so it is given pi times over.
  const L = manifest.light || {};
  // The colour as render-scene gives it to pyrender: the scene's hex colour taken as linear
  // light, not decoded (decoded, Rainier's low sun went from amber to deep orange and its
  // firs and meadow leaves drew orange-brown).
  const sunColor = new THREE.Color().setRGB(...(L.sunColor || [1, 0.97, 0.92]), THREE.LinearSRGBColorSpace);
  const sun = new THREE.DirectionalLight(sunColor, L.sunIntensity ?? 2.2);
  const dir = new THREE.Vector3().fromArray(L.sunDir || [0.4, 0.8, 0.3]).normalize();   // toward the sun
  sun.position.copy(dir.clone().multiplyScalar(100));
  s.add(sun, sun.target);
  // The scene light (lighting.glsl): the shade's tone, the air, and the sun's shadow map,
  // fitted round the capture point (the walk stays within a few metres of it).
  U.ifTone.value.fromArray(L.shadowTone || [1, 1, 1]);
  U.skyZen.value.fromArray(L.skyZenith || [0.25, 0.35, 0.55]);
  U.skyHor.value.fromArray(L.skyHorizon || [0.6, 0.65, 0.7]);
  const hz = L.haze || {};
  U.ifHaze.value.set(...(hz.color || [0.8, 0.85, 0.9]), Number(hz.scaleM) || 1e9);
  if (params.get('haze') === '0') U.ifHaze.value.w = 1e9;            // test: no air
  const gr = Array.isArray(L.grade) && L.grade.length === 3 && params.get('grade') !== '0' ? L.grade : [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  U.ifGradeR.value.set(...gr[0]); U.ifGradeG.value.set(...gr[1]); U.ifGradeB.value.set(...gr[2]);
  const small = /Mobi|Android|iPhone|iPad|Quest|OculusBrowser/i.test(navigator.userAgent);
  renderer.shadowMap.enabled = !!(L.shadowTone && LIGHT.chunks) && params.get('shadows') !== '0';
  if (renderer.shadowMap.enabled) {
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.shadowMap.autoUpdate = false;
    renderer.shadowMap.needsUpdate = true;
    const R = Math.min(Number(L.shadowRadiusM) || 60, small ? 35 : 200), D = 400;
    const size = small ? 1024 : R > 75 ? 4096 : 2048;
    const c = new THREE.Vector3().fromArray(manifest.camera?.position || [0, 0, 0]);
    sun.castShadow = true;
    sun.shadow.mapSize.set(size, size);
    sun.position.copy(c).addScaledVector(dir, 0.5 * D);
    sun.target.position.copy(c);
    const sc = sun.shadow.camera;
    sc.left = -R; sc.right = R; sc.top = R; sc.bottom = -R; sc.near = 0.1; sc.far = D;
    sc.updateProjectionMatrix();
    sun.shadow.bias = -0.0003;
    sun.shadow.normalBias = 0.04 * (R / 60) * (2048 / Math.max(size, 2048));
    sun.shadow.radius = 2;
  }
  const amb = new THREE.Color().fromArray(L.ambient || [0.3, 0.32, 0.36]);   // linear
  s.add(new THREE.AmbientLight(amb, Math.PI));
  renderer.toneMapping = THREE.LinearToneMapping;     // exposure only, no curve
  renderer.toneMappingExposure = Number(L.exposure) || 1.0;
}

// ── motion ──────────────────────────────────────────────────────────────────
function setupMotion(motion) {
  const w = motion.wind || {};
  const dir = new THREE.Vector2().fromArray(w.dir || [0, 1]);
  if (dir.lengthSq() < 1e-9) dir.set(0, 1);
  dir.normalize();
  U.wind.value.set(dir.x, dir.y, Math.max(w.speedMs || 2, 0.5), 25);
  const wa = motion.water || {};
  U.flowPeriod.value = wa.flowPeriodS || 2.0;
  const L = state?.manifest?.light || {};
  U.sunL.value.fromArray(L.sunDir || [0.4, 0.8, 0.3]).normalize();
  U.sunC.value.fromArray(L.sunColor || [1, 0.97, 0.92]);
  U.surf.value.set(wa.waveSpeedMs || 3.0, wa.swellPeriodS || 10.0);
}

// ── camera and walking ──────────────────────────────────────────────────────
const look = { yaw: 0, pitch: 0 };
const keys = new Set();
const pad = { active: false, x: 0, y: 0, id: null };
const raycaster = new THREE.Raycaster();
const DOWN = new THREE.Vector3(0, -1, 0);

function setupCamera(c) {
  const aspect = window.innerWidth / window.innerHeight;
  if (camera) rig.remove(camera);
  // A telephoto photograph (under 30 degrees tall) is a telescope to walk around in: the scene
  // opens at a walking field of view instead. ?fov=photo keeps the photograph's own, ?fov=N
  // sets one, and F switches between the two.
  const photoFov = c.fovYDeg || 60;
  const fovParam = params.get('fov');
  const walkFov = fovParam === 'photo' ? photoFov : (Number(fovParam) || (photoFov < 30 ? 45 : photoFov));
  camera = new THREE.PerspectiveCamera(walkFov, aspect, 0.05, c.far || 6000);
  camera.userData.photoFov = photoFov;
  camera.userData.walkFov = walkFov;
  rig.add(camera);
  const pos = new THREE.Vector3().fromArray(c.position || [0, 1.7, 0]);
  const fwd = new THREE.Vector3().fromArray(c.forward || [0, 0, 1]).normalize();
  state.start = { pos: pos.clone(), fwd: fwd.clone(), radius: c.walkRadiusM ?? 3.0, eye: c.eyeHeightM ?? null };
  state.ground = sampleGround(pos.x, pos.z, state.start.radius);
  // The capture camera's height above the ground under it, kept while walking.
  const g = groundAt(pos.x, pos.z);
  state.start.eyeAbove = g === null ? null : pos.y - g;
  resetView();
  applySize();
}

function resetView() {
  if (!state) return;
  if (renderer.xr.isPresenting) { xr.calibrate = true; return; }
  rig.position.set(0, 0, 0); rig.rotation.set(0, 0, 0); rig.updateMatrixWorld();
  const { pos, fwd } = state.start;
  camera.position.copy(pos);
  look.yaw = Math.atan2(fwd.x, fwd.z);
  look.pitch = Math.asin(THREE.MathUtils.clamp(fwd.y, -1, 1));
  applyLook();
}

function applyLook() {
  const cp = Math.cos(look.pitch);
  const dir = new THREE.Vector3(Math.sin(look.yaw) * cp, Math.sin(look.pitch), Math.cos(look.yaw) * cp);
  camera.up.set(0, 1, 0);
  camera.lookAt(camera.position.clone().add(dir));
}

function castGround(x, z) {
  if (!state || !state.terrain.length) return null;
  raycaster.set(new THREE.Vector3(x, 1e4, z), DOWN);
  raycaster.far = 2e4;
  const hit = raycaster.intersectObjects(state.terrain, false)[0];
  return hit ? hit.point.y : null;
}

// The ground under the walkable disc, sampled once at load on a small grid (a ray against
// the whole terrain mesh per step stalled Rainier's 160k triangles), read bilinearly.
function sampleGround(cx, cz, radius) {
  const n = 11, half = radius + 1.0, step = (2 * half) / (n - 1);
  const h = new Float32Array(n * n);
  let any = false;
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const y = castGround(cx - half + i * step, cz - half + j * step);
    h[j * n + i] = y === null ? NaN : y; any = any || y !== null;
  }
  return any ? { cx, cz, half, step, n, h } : null;
}

function groundAt(x, z) {
  const g = state && state.ground;
  if (!g) return castGround(x, z);
  const fx = (x - (g.cx - g.half)) / g.step, fz = (z - (g.cz - g.half)) / g.step;
  if (fx < 0 || fz < 0 || fx > g.n - 1 || fz > g.n - 1) return castGround(x, z);
  const i = Math.min(Math.floor(fx), g.n - 2), j = Math.min(Math.floor(fz), g.n - 2);
  const u = fx - i, v = fz - j;
  const a = g.h[j * g.n + i], b = g.h[j * g.n + i + 1], c = g.h[(j + 1) * g.n + i], d = g.h[(j + 1) * g.n + i + 1];
  const y = (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v;
  return Number.isFinite(y) ? y : castGround(x, z);
}

function walk(dt) {
  if (!state || !camera || renderer.xr.isPresenting) return;
  let fx = 0, fz = 0;
  if (keys.has('KeyW') || keys.has('ArrowUp')) fz += 1;
  if (keys.has('KeyS') || keys.has('ArrowDown')) fz -= 1;
  if (keys.has('KeyA') || keys.has('ArrowLeft')) fx -= 1;
  if (keys.has('KeyD') || keys.has('ArrowRight')) fx += 1;
  if (pad.active) { fx += pad.x; fz += -pad.y; }
  if (!fx && !fz) return;
  const speed = 1.6;   // m/s, a stroll
  const sy = Math.sin(look.yaw), cy = Math.cos(look.yaw);
  // Forward is (sin yaw, cos yaw); right is forward x up = (-cos yaw, sin yaw) in this frame.
  const dx = (sy * fz - cy * fx) * speed * dt;
  const dz = (cy * fz + sy * fx) * speed * dt;
  const { pos, radius } = state.start;
  let nx = camera.position.x + dx, nz = camera.position.z + dz;
  const ox = nx - pos.x, oz = nz - pos.z, r = Math.hypot(ox, oz);
  if (r > radius) { nx = pos.x + ox * radius / r; nz = pos.z + oz * radius / r; }
  camera.position.x = nx; camera.position.z = nz;
  const g = groundAt(nx, nz);
  if (g !== null && state.start.eyeAbove !== null) camera.position.y = g + state.start.eyeAbove;
  applyLook();
}

// Pointer look (mouse and touch on the stage).
const stage = $('stage');
let drag = null;
stage.addEventListener('pointerdown', (e) => { drag = { id: e.pointerId, x: e.clientX, y: e.clientY }; stage.setPointerCapture(e.pointerId); });
stage.addEventListener('pointermove', (e) => {
  if (!drag || drag.id !== e.pointerId || !camera) return;
  const k = THREE.MathUtils.degToRad(camera.fov) / window.innerHeight;
  // Drag the world: moving the pointer right turns the view left.
  look.yaw += (e.clientX - drag.x) * k;
  look.pitch = THREE.MathUtils.clamp(look.pitch + (e.clientY - drag.y) * k, -1.45, 1.45);
  drag.x = e.clientX; drag.y = e.clientY;
  applyLook();
});
const endDrag = (e) => { if (drag && drag.id === e.pointerId) drag = null; };
stage.addEventListener('pointerup', endDrag);
stage.addEventListener('pointercancel', endDrag);

// Touch pad.
const padEl = $('pad'), knob = padEl.querySelector('.vpad__knob');
function padMove(e) {
  const r = padEl.getBoundingClientRect();
  let x = (e.clientX - (r.left + r.width / 2)) / (r.width / 2);
  let y = (e.clientY - (r.top + r.height / 2)) / (r.height / 2);
  const n = Math.hypot(x, y); if (n > 1) { x /= n; y /= n; }
  pad.x = x; pad.y = y;
  knob.style.transform = `translate(${x * 33}px, ${y * 33}px)`;
}
padEl.addEventListener('pointerdown', (e) => { pad.active = true; pad.id = e.pointerId; padEl.setPointerCapture(e.pointerId); padMove(e); e.stopPropagation(); });
padEl.addEventListener('pointermove', (e) => { if (pad.active && pad.id === e.pointerId) padMove(e); });
const padEnd = (e) => { if (pad.id === e.pointerId) { pad.active = false; pad.x = pad.y = 0; knob.style.transform = ''; } };
padEl.addEventListener('pointerup', padEnd);
padEl.addEventListener('pointercancel', padEnd);

// Keys.
window.addEventListener('keydown', (e) => {
  if (e.target && (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT')) return;
  if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.code)) { keys.add(e.code); e.preventDefault(); }
  else if (e.code === 'Space') { togglePlay(); e.preventDefault(); }
  else if (e.code === 'KeyM') toggleMotion();
  else if (e.code === 'KeyR') resetView();
  else if (e.code === 'KeyF' && camera && camera.userData.photoFov !== camera.userData.walkFov) {
    camera.fov = Math.abs(camera.fov - camera.userData.photoFov) < 0.01 ? camera.userData.walkFov : camera.userData.photoFov;
    camera.updateProjectionMatrix();
  }
  else if (e.code === 'KeyQ') cycleQuality();
  else if (e.code === 'KeyH') toggleHelp();
  else if (e.code === 'KeyN' && !$('btn-sound').hidden) toggleSound();
});
window.addEventListener('keyup', (e) => keys.delete(e.code));
window.addEventListener('blur', () => keys.clear());

// ── controls ────────────────────────────────────────────────────────────────
function togglePlay() {
  playing = !playing;
  $('btn-play').textContent = playing ? 'Pause' : 'Play';
  $('btn-play').setAttribute('aria-pressed', String(playing));
}
function toggleMotion() {
  motionOn = !motionOn;
  $('btn-motion').textContent = motionOn ? 'Motion on' : 'Motion off';
  $('btn-motion').setAttribute('aria-pressed', String(motionOn));
}
// Sound (sound.js): off until asked for, since a browser plays nothing before a click or key.
const sound = new SceneSound();
async function toggleSound() {
  const on = await sound.toggle();
  $('btn-sound').textContent = on ? 'Sound on' : 'Sound off';
  $('btn-sound').setAttribute('aria-pressed', String(on));
}
function cycleQuality() {
  quality = quality === 'auto' ? 'high' : quality === 'high' ? 'low' : 'auto';
  $('btn-quality').textContent = `Quality: ${quality}`;
  applySize();
}
function toggleHelp() {
  const h = $('help'); h.hidden = !h.hidden;
  $('btn-help').setAttribute('aria-expanded', String(!h.hidden));
}
$('btn-play').addEventListener('click', togglePlay);
$('btn-motion').addEventListener('click', toggleMotion);
$('btn-reset').addEventListener('click', resetView);
$('btn-quality').addEventListener('click', cycleQuality);
$('btn-sound').addEventListener('click', toggleSound);
$('btn-help').addEventListener('click', toggleHelp);
$('scene-pick').addEventListener('change', (e) => { location.hash = e.target.value; });
window.addEventListener('hashchange', () => loadScene(location.hash.slice(1)));
window.addEventListener('resize', applySize);

// ── VR (WebXR immersive-vr) ─────────────────────────────────────────────────
// Guarded throughout: without navigator.xr nothing here runs and the button stays hidden.
const xr = { calibrate: true, turnReady: [true, true], controllers: [] };
const _head = new THREE.Vector3(), _fwd = new THREE.Vector3(), _q = new THREE.Quaternion();

function headWorld(out) { camera.updateMatrixWorld(); return out.setFromMatrixPosition(camera.matrixWorld); }

function xrCalibrate() {
  // The headset's position inside the rig (local-floor: y is the wearer's own eye height)
  // is known once frames arrive. Turn the rig so that the headset's forward is the capture
  // camera's, then move it so that the eye stands at the capture point at its height.
  const { pos, fwd } = state.start;
  const yaw = Math.atan2(fwd.x, fwd.z);
  // Headset's own yaw in the rig (its view direction is -Z).
  _fwd.set(0, 0, -1).applyQuaternion(camera.quaternion);
  const headYaw = Math.atan2(_fwd.x, _fwd.z);
  rig.rotation.set(0, yaw - headYaw, 0);
  rig.position.set(0, 0, 0);
  rig.updateMatrixWorld();
  headWorld(_head);
  rig.position.set(pos.x - _head.x, pos.y - _head.y, pos.z - _head.z);
  rig.updateMatrixWorld();
  xr.calibrate = 0;
}

function xrUpdate(dt) {
  if (!state || !camera) return;
  // Calibrate on the second frame of a session: the headset's pose reaches the camera
  // during the first frame's render.
  if (xr.calibrate) { xr.calibrate = xr.calibrate === true ? 1 : xr.calibrate - 1; if (xr.calibrate <= 0) xrCalibrate(); return; }
  const session = renderer.xr.getSession();
  if (!session) return;
  let mx = 0, my = 0, turn = 0;
  for (const src of session.inputSources) {
    const gp = src.gamepad;
    if (!gp || gp.axes.length < 2) continue;
    const ax = gp.axes.length >= 4 ? gp.axes[2] : gp.axes[0];
    const ay = gp.axes.length >= 4 ? gp.axes[3] : gp.axes[1];
    if (src.handedness === 'right') turn = ax;
    else { mx = ax; my = ay; }
  }
  // Snap turn, 30 degrees, about the head.
  const ti = 0;
  if (Math.abs(turn) > 0.7 && xr.turnReady[ti]) {
    xr.turnReady[ti] = false;
    headWorld(_head);
    const a = THREE.MathUtils.degToRad(turn > 0 ? -30 : 30);
    _q.setFromAxisAngle(new THREE.Vector3(0, 1, 0), a);
    rig.position.sub(_head).applyQuaternion(_q).add(_head);
    rig.quaternion.premultiply(_q);
    rig.updateMatrixWorld();
  } else if (Math.abs(turn) < 0.3) xr.turnReady[ti] = true;
  // Walk, head-relative, within the walk radius and on the ground.
  headWorld(_head);
  if (Math.abs(mx) > 0.15 || Math.abs(my) > 0.15) {
    camera.getWorldDirection(_fwd); _fwd.y = 0;
    if (_fwd.lengthSq() > 1e-6) _fwd.normalize();
    const right = new THREE.Vector3(-_fwd.z, 0, _fwd.x);
    const speed = 1.6 * dt;
    const dx = (_fwd.x * -my + right.x * mx) * speed, dz = (_fwd.z * -my + right.z * mx) * speed;
    const { pos, radius } = state.start;
    let nx = _head.x + dx, nz = _head.z + dz;
    const ox = nx - pos.x, oz = nz - pos.z, r = Math.hypot(ox, oz);
    if (r > radius) { nx = pos.x + ox * radius / r; nz = pos.z + oz * radius / r; }
    rig.position.x += nx - _head.x; rig.position.z += nz - _head.z;
    _head.x = nx; _head.z = nz;
  }
  // Keep the eye at the capture camera's height above the ground under it.
  const g = groundAt(_head.x, _head.z);
  if (g !== null && state.start.eyeAbove !== null) {
    const want = g + state.start.eyeAbove;
    rig.position.y += (want - _head.y) * Math.min(1, dt * 6);
  }
  rig.updateMatrixWorld();
}

function setupControllers() {
  const factory = new XRControllerModelFactory();
  const rayGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, -1)]);
  for (let i = 0; i < 2; i++) {
    const ray = renderer.xr.getController(i);
    const line = new THREE.Line(rayGeo, new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.5 }));
    line.scale.z = 2;
    ray.add(line);
    rig.add(ray);
    const grip = renderer.xr.getControllerGrip(i);
    grip.add(factory.createControllerModel(grip));
    rig.add(grip);
  }
}

async function setupVR() {
  const btn = $('btn-vr');
  if (!btn || !('xr' in navigator) || !navigator.xr) return;
  let ok = false;
  try { ok = await navigator.xr.isSessionSupported('immersive-vr'); } catch (e) { ok = false; }
  if (!ok) return;
  btn.hidden = false;
  setupControllers();
  let session = null;
  btn.addEventListener('click', async () => {
    if (session) { session.end(); return; }
    try {
      renderer.xr.setFramebufferScaleFactor(0.9);
      session = await navigator.xr.requestSession('immersive-vr', { optionalFeatures: ['local-floor', 'bounded-floor'] });
      await renderer.xr.setSession(session);
      xr.calibrate = true;
      btn.textContent = 'Exit VR';
      session.addEventListener('end', () => {
        session = null;
        btn.textContent = 'Enter VR';
        rig.position.set(0, 0, 0); rig.rotation.set(0, 0, 0); rig.updateMatrixWorld();
        applySize();
        resetView();
      });
    } catch (e) {
      session = null;
      console.warn('VR session not started:', e && e.message);
    }
  });
}

// ── loop ────────────────────────────────────────────────────────────────────
function renderOnce() {
  if (!scene || !camera) return;
  U.animTime.value = motionOn ? simTime : 0;
  if (state.movers.length) poseMovers(U.animTime.value);
  if (state.grass) grassBudget(state);
  // The shadow map is drawn once; again each frame only while boats move through it.
  if (renderer.shadowMap.enabled && state.movers.length && motionOn) renderer.shadowMap.needsUpdate = true;
  renderer.render(scene, camera);
}

renderer.setAnimationLoop(() => {
  const dt = Math.min(clock.getDelta(), 0.1);
  if (!scene || !camera) return;
  if (playing && motionOn) simTime += dt;
  adaptScale(dt);
  walk(dt);
  if (renderer.xr.isPresenting) xrUpdate(dt);
  renderOnce();
  sound.update(camera, dt);
});

let released = false;
function release() {
  if (!SHOT || released) return;
  released = true;
  fetch('/__release').catch(() => {});
}

if (!location.hash) {
  // First visit: show the help once.
  try { if (!localStorage.getItem('intoframe.viewer.help')) { toggleHelp(); localStorage.setItem('intoframe.viewer.help', '1'); } } catch (e) { /* storage blocked */ }
}
applySize();
setupVR();
loadScene((location.hash || '#paris').slice(1));
