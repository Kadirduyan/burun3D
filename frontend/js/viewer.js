// Three.js goruntuleyici: oncesi/sonrasi ayni kamera, tek / yan yana / perde, olcum katmani, fark haritasi.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { Deformer, MEASURES, measureAll, measurePoint, MM } from "./tools.js";
import { sessionJson, sessionUrl } from "./api.js";

export const STD_VIEWS = [
  { id: "front", label: "Ön", yaw: 0, pitch: 0 },
  { id: "right45", label: "Sağ 45°", yaw: 45, pitch: 0 },
  { id: "left45", label: "Sol 45°", yaw: -45, pitch: 0 },
  { id: "right90", label: "Sağ profil", yaw: 90, pitch: 0 },
  { id: "left90", label: "Sol profil", yaw: -90, pitch: 0 },
  { id: "bottom", label: "Alt", yaw: 0, pitch: -65 },
];
const FOV = 22;
const DIST = 0.62;

/** Kamera konumu: +yaw = burun goruntunun sagina bakar (fotograf kuraliyla ayni). */
export function viewOffset(v, dist = DIST) {
  const y = THREE.MathUtils.degToRad(v.yaw), p = THREE.MathUtils.degToRad(v.pitch);
  return new THREE.Vector3(-Math.sin(y) * Math.cos(p) * dist, Math.sin(p) * dist, Math.cos(y) * Math.cos(p) * dist);
}

// turbo renk haritasi (yaklasik)
export function turbo(t) {
  t = Math.min(1, Math.max(0, t));
  const r = 0.1357 + t * (4.5974 - t * (42.3277 - t * (130.5887 - t * (150.5666 - t * 58.1375))));
  const g = 0.0914 + t * (2.1856 + t * (4.8052 - t * (14.0195 - t * (4.2109 + t * 2.7747))));
  const b = 0.1067 + t * (12.5925 - t * (60.1097 - t * (109.0745 - t * (88.5066 - t * 26.8183))));
  return [Math.min(1, Math.max(0, r)), Math.min(1, Math.max(0, g)), Math.min(1, Math.max(0, b))];
}

function makeScene() {
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xffffff, 0xd9d2cc, 1.9));
  const key = new THREE.DirectionalLight(0xffffff, 1.1);
  scene.add(key, key.target);
  return { scene, key };
}

export class Viewer {
  constructor(canvas, overlay, stage) {
    this.canvas = canvas;
    this.overlay = overlay;
    this.stage = stage;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.camera = new THREE.PerspectiveCamera(FOV, 1, 0.01, 10);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.minDistance = 0.18;
    this.controls.maxDistance = 1.6;
    this.A = makeScene();   // oncesi
    this.B = makeScene();   // sonrasi
    this.mode = "single";
    this.curtain = 0.5;
    this.showMeasure = false;
    this.showHeat = false;
    this.heatMax = 4;
    this.tween = null;
    this.loaded = false;
    this.onMeasure = null;   // (before, after) => void
    new ResizeObserver(() => this.resize()).observe(stage);
    this.resize();
    const loop = (t) => { this.frame(t); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  }

  resize() {
    const w = this.stage.clientWidth, h = this.stage.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    const dpr = Math.min(window.devicePixelRatio, 2);
    this.overlay.width = Math.round(w * dpr);
    this.overlay.height = Math.round(h * dpr);
    this.W = w; this.H = h; this.dpr = dpr;
  }

  dispose() {
    for (const S of [this.A, this.B]) {
      if (S.mesh) { S.scene.remove(S.mesh); S.mesh.geometry.dispose(); }
      S.mesh = null;
    }
    this.texMat?.map?.dispose();
    this.loaded = false;
  }

  async load(session) {
    const meta = await sessionJson(session, "meta.json");
    const gltf = await new GLTFLoader().loadAsync(sessionUrl(session, "model.glb"));
    let src = null;
    gltf.scene.traverse((o) => { if (o.isMesh && !src) src = o; });
    if (!src) throw new Error("GLB içinde mesh yok");
    this.dispose();
    this.meta = meta;
    this.session = session;
    const g0 = src.geometry;
    if (!g0.index) g0.setIndex([...Array(g0.attributes.position.count).keys()]);
    if (!g0.attributes.normal) g0.computeVertexNormals();
    this.def = new Deformer(meta, g0.attributes.position.array, g0.index.array);
    const map = src.material.map || null;
    if (map) {
      map.colorSpace = THREE.SRGBColorSpace;
      map.anisotropy = this.renderer.capabilities.getMaxAnisotropy();   // egik bakista (burun alti, kulak) keskin
      map.minFilter = THREE.LinearMipmapLinearFilter; map.magFilter = THREE.LinearFilter;
      map.generateMipmaps = true; map.needsUpdate = true;
    }
    this.texMat = new THREE.MeshStandardMaterial({ map, roughness: 0.92, metalness: 0, color: map ? 0xffffff : 0xd9b8a3 });
    this.heatMat = new THREE.MeshLambertMaterial({ vertexColors: true });
    const gA = g0.clone(), gB = g0.clone();
    gB.setAttribute("color", new THREE.BufferAttribute(new Float32Array(gB.attributes.position.count * 3), 3));
    this.A.mesh = new THREE.Mesh(gA, this.texMat);
    this.B.mesh = new THREE.Mesh(gB, this.texMat);
    this.A.scene.add(this.A.mesh);
    this.B.scene.add(this.B.mesh);
    // oncesi de ayni dikissiz normallerle
    const N0 = this.def.normals(this.def.base);
    this.def.writeGeometry(gA, this.def.base, N0);
    this.P = new Float32Array(this.def.base.length);
    this.N = new Float32Array(this.def.base.length);
    this.values = this.def.zeroValues();
    // odak: burun (nasion ile uc arasi)
    const mv = meta.measure || {};
    const pick = (k) => (mv[k] !== undefined ? new THREE.Vector3(...measurePoint(this.def.base, mv[k])) : null);
    const n = pick("nasion"), t = pick("pronasale");
    this.target = n && t ? n.clone().lerp(t, 0.5).add(new THREE.Vector3(0, -0.01, -0.02)) : new THREE.Vector3(0, -0.03, 0.05);
    this.controls.target.copy(this.target);
    this.measureBefore = measureAll(this.def.base, mv);
    this.loaded = true;
    this.setValues(this.values);
    this.setView("front", false);
    return meta;
  }

  setValues(values) {
    if (!this.loaded) return;
    this.values = { ...values };
    this.def.compute(this.values, this.P);
    this.def.normals(this.P, this.N);
    this.def.writeGeometry(this.B.mesh.geometry, this.P, this.N);
    this.measureAfter = measureAll(this.P, this.meta.measure || {});
    if (this.showHeat) this.updateHeat();
    this.onMeasure?.(this.measureBefore, this.measureAfter);
  }

  updateHeat() {
    const d = this.def.displacementMm(this.P);
    let mx = 0;
    for (const v of d) if (v > mx) mx = v;
    this.heatMax = Math.max(1, Math.ceil(mx));
    const col = this.B.mesh.geometry.attributes.color, g2f = this.def.g2f;
    for (let g = 0; g < g2f.length; g++) {
      const [r, gg, b] = d[g2f[g]] < 0.05 ? [0.62, 0.66, 0.70] : turbo(d[g2f[g]] / this.heatMax);
      col.array[3 * g] = r; col.array[3 * g + 1] = gg; col.array[3 * g + 2] = b;
    }
    col.needsUpdate = true;
  }

  setHeat(on) {
    this.showHeat = on;
    if (!this.loaded) return;
    if (on) this.updateHeat();
    this.B.mesh.material = on ? this.heatMat : this.texMat;
  }

  setMode(m) { this.mode = m; }

  setView(id, animate = true) {
    const v = STD_VIEWS.find((s) => s.id === id);
    if (!v) return;
    this.currentView = id;
    const off = viewOffset(v, id === "bottom" ? DIST * 0.8 : DIST);
    const toPos = this.target.clone().add(off);
    if (!animate) {
      this.camera.position.copy(toPos);
      this.controls.target.copy(this.target);
      this.controls.update();
      return;
    }
    // kuresel ara degerleme: hedef etrafinda yumusak donus
    const from = new THREE.Spherical().setFromVector3(this.camera.position.clone().sub(this.controls.target));
    const to = new THREE.Spherical().setFromVector3(off);
    let dth = to.theta - from.theta;
    if (dth > Math.PI) dth -= 2 * Math.PI;
    if (dth < -Math.PI) dth += 2 * Math.PI;
    this.tween = { t0: performance.now(), dur: 650, from, to, dth, tFrom: this.controls.target.clone() };
  }

  _applyTween(now) {
    const tw = this.tween;
    let k = Math.min(1, (now - tw.t0) / tw.dur);
    const e = k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
    const s = new THREE.Spherical(
      tw.from.radius + (tw.to.radius - tw.from.radius) * e,
      tw.from.phi + (tw.to.phi - tw.from.phi) * e,
      tw.from.theta + tw.dth * e,
    );
    const tg = tw.tFrom.clone().lerp(this.target, e);
    this.controls.target.copy(tg);
    this.camera.position.copy(tg).add(new THREE.Vector3().setFromSpherical(s));
    this.camera.lookAt(tg);
    if (k >= 1) this.tween = null;
  }

  /** Bir sahneyi bir alt-pencereye cizer (CSS piksel) */
  _draw(S, cam, x, y, w, h, sc = null) {
    const r = this.renderer;
    S.key.position.copy(cam.position).add(new THREE.Vector3(0.15, 0.25, 0));
    S.key.target.position.copy(this.controls.target);
    r.setViewport(x, y, w, h);
    if (sc) r.setScissor(...sc); else r.setScissor(x, y, w, h);
    r.render(S.scene, cam);
  }

  frame(now) {
    if (!this.W) return;
    if (this.tween) this._applyTween(now);
    else this.controls.update();
    const r = this.renderer, W = this.W, H = this.H;
    r.setScissorTest(false);
    r.setViewport(0, 0, W, H);
    r.setClearColor(0x000000, 0);
    r.clear();
    r.setScissorTest(true);
    const ctx = this.overlay.getContext("2d");
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    if (!this.loaded) return;
    if (this.mode === "side") {
      const hw = Math.floor(W / 2);
      this.camera.aspect = hw / H;
      this.camera.updateProjectionMatrix();
      this._draw(this.A, this.camera, 0, 0, hw, H);
      this._draw(this.B, this.camera, hw, 0, W - hw, H);
      if (this.showMeasure) {
        this.drawMeasures(ctx, this.def.base, 0, hw, H, "#0d4a5e");
        this.drawMeasures(ctx, this.P, hw, W - hw, H, "#0e8a6d");
      }
      ctx.fillStyle = "rgba(13,74,94,.35)";
      ctx.fillRect(hw - 0.5, 0, 1, H);
    } else {
      this.camera.aspect = W / H;
      this.camera.updateProjectionMatrix();
      if (this.mode === "curtain") {
        const cx = Math.round(W * this.curtain);
        // ayni tam ekran projeksiyon, yalniz makas (scissor) bolgesi farkli
        this._draw(this.A, this.camera, 0, 0, W, H, [0, 0, cx, H]);        // sol: oncesi
        this._draw(this.B, this.camera, 0, 0, W, H, [cx, 0, W - cx, H]);   // sag: sonrasi
        // ayni projeksiyon: olcumler sonrasi icin
        if (this.showMeasure) this.drawMeasures(ctx, this.P, 0, W, H, "#0e8a6d");
      } else {
        this._draw(this.B, this.camera, 0, 0, W, H);
        if (this.showMeasure) this.drawMeasures(ctx, this.P, 0, W, H, "#0e8a6d");
      }
    }
    r.setScissorTest(false);
  }

  /** Olcum cizgileri: kose indeksleri araclarla birlikte hareket eder */
  drawMeasures(ctx, P, x0, w, h, color) {
    const mv = this.meta.measure || {};
    const vals = measureAll(P, mv);
    const proj = (i) => {
      const v = new THREE.Vector3(...measurePoint(P, i)).project(this.camera);
      return [x0 + ((v.x + 1) / 2) * w, ((1 - v.y) / 2) * h, v.z];
    };
    // gorunume uygun olcumler (kamera yawindan)
    const off = this.camera.position.clone().sub(this.controls.target);
    const yaw = THREE.MathUtils.radToDeg(Math.atan2(-off.x, off.z));
    const pitch = THREE.MathUtils.radToDeg(Math.asin(off.y / off.length()));
    const near = pitch < -35 ? "bottom" : Math.abs(yaw) < 22 ? "front" : Math.abs(yaw) < 67 ? (yaw > 0 ? "right45" : "left45") : yaw > 0 ? "right90" : "left90";
    ctx.save();
    ctx.lineWidth = 2;
    ctx.font = "600 12.5px Segoe UI, system-ui, sans-serif";
    const placed = [];   // etiket kutulari: ust uste binmesin
    for (const m of MEASURES) {
      if (!m.views.includes(near) || vals[m.id] === undefined) continue;
      const pts = m.pts.map((k) => proj(mv[k]));
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.beginPath();
      if (m.kind === "dist") { ctx.moveTo(pts[0][0], pts[0][1]); ctx.lineTo(pts[1][0], pts[1][1]); }
      else { ctx.moveTo(pts[0][0], pts[0][1]); ctx.lineTo(pts[1][0], pts[1][1]); ctx.lineTo(pts[2][0], pts[2][1]); }
      ctx.stroke();
      for (const p of pts) { ctx.beginPath(); ctx.arc(p[0], p[1], 3.2, 0, Math.PI * 2); ctx.fill(); }
      const lp = m.kind === "dist" ? [(pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2] : pts[1];
      const txt = `${m.name}: ${vals[m.id].toFixed(1).replace(".", ",")}${m.kind === "dist" ? " mm" : "°"}`;
      const tw = ctx.measureText(txt).width;
      const lx = Math.min(x0 + w - tw - 10, Math.max(x0 + 4, lp[0] + 10));
      let ly = lp[1] - 8;
      for (let k = 0; k < 12 && placed.some((b) => lx < b[0] + b[2] && lx + tw > b[0] && Math.abs(ly - b[1]) < 19); k++) ly += 19;
      placed.push([lx - 4, ly, tw + 8]);
      ctx.fillStyle = "rgba(255,255,255,.9)";
      ctx.fillRect(lx - 4, ly - 13, tw + 8, 18);
      ctx.fillStyle = color;
      ctx.fillText(txt, lx, ly);
    }
    ctx.restore();
  }

  /** Pafta icin: verilen gorunumden oncesi + sonrasi goruntuleri (dataURL degil canvas) */
  renderViews(size = 520) {
    const r = new THREE.WebGLRenderer({ antialias: true, alpha: false, preserveDrawingBuffer: true });
    r.setSize(size, size, false);
    r.outputColorSpace = THREE.SRGBColorSpace;
    r.setClearColor(0xffffff, 1);
    const cam = new THREE.PerspectiveCamera(FOV, 1, 0.01, 10);
    const out = {};
    const prevMat = this.B.mesh.material;
    this.B.mesh.material = this.texMat;
    for (const v of STD_VIEWS) {
      cam.position.copy(this.target).add(viewOffset(v, 1.2 * (v.id === "bottom" ? DIST * 0.8 : DIST)));
      cam.lookAt(this.target);
      out[v.id] = {};
      for (const [k, S] of [["before", this.A], ["after", this.B]]) {
        S.key.position.copy(cam.position).add(new THREE.Vector3(0.15, 0.25, 0));
        S.key.target.position.copy(this.target);
        r.render(S.scene, cam);
        const c = document.createElement("canvas");
        c.width = c.height = size;
        c.getContext("2d").drawImage(r.domElement, 0, 0);
        out[v.id][k] = c;
      }
    }
    this.B.mesh.material = prevMat;
    r.dispose();
    return out;
  }

  /** Duzenlenmis modeli GLB olarak (dokulu) */
  async exportEditedGlb() {
    const { GLTFExporter } = await import("three/addons/exporters/GLTFExporter.js");
    const mesh = new THREE.Mesh(this.B.mesh.geometry.clone(), this.texMat);
    mesh.geometry.deleteAttribute("color");
    return new Promise((res, rej) =>
      new GLTFExporter().parse(mesh, (b) => res(new Blob([b], { type: "model/gltf-binary" })), rej, { binary: true }));
  }

  /** Bir aracin mm etkisini dogrula: ref koselerin hareketi (konsol testi icin) */
  probe(toolId, value) {
    const t = this.def.tools[toolId];
    const vals = { ...this.def.zeroValues(), [toolId]: value };
    const P = this.def.compute(vals);
    const ref = t.ref || [];
    if (t.type === "linear" && ref.length === 2 && ["tip_width", "alar_base", "dorsum_width", "alar_flare"].includes(toolId)) {
      const w0 = Math.abs(this.def.base[3 * ref[0]] - this.def.base[3 * ref[1]]);
      const w1 = Math.abs(P[3 * ref[0]] - P[3 * ref[1]]);
      return (w1 - w0) / MM;
    }
    const i = 3 * ref[0];
    return Math.hypot(P[i] - this.def.base[i], P[i + 1] - this.def.base[i + 1], P[i + 2] - this.def.base[i + 2]) / MM;
  }
}
