// 12 burun araci: meta.json'daki tabanlar FLAME kose indeksindedir (metre).
// Sira Python apply_tools ile ayni: once dogrusal araclar, sonra donus (uc kalkikligi).
// Kaydirici degeri modelde birebir o kadar mm / derece / % degisim yapar (kalibrasyon: tools/test_step3.py).

export const MM = 0.001;

export function fmtValue(v, unit, signed = true) {
  const digits = unit === "mm" ? 1 : 0;
  const s = Math.abs(v).toFixed(digits).replace(".", ",");
  const sign = !signed || Math.abs(v) < 1e-9 ? "" : v > 0 ? "+" : "−";
  if (unit === "%") return `${sign}${s} %`;
  if (unit === "°") return `${sign}${s}°`;
  return `${sign}${s} mm`;
}
export const stepFor = (unit) => (unit === "mm" ? 0.1 : unit === "°" ? 0.5 : 1);

export class Deformer {
  /** meta: meta.json; glbPositions: GLB position dizisi; glbIndex: ucgen indeksleri (GLB) */
  constructor(meta, glbPositions, glbIndex) {
    this.g2f = Int32Array.from(meta.glb_to_flame);
    let nF = 0;
    for (const f of this.g2f) if (f + 1 > nF) nF = f + 1;
    this.nF = nF;
    this.base = new Float32Array(nF * 3);
    for (let g = 0; g < this.g2f.length; g++) {
      const f = this.g2f[g];
      this.base[3 * f] = glbPositions[3 * g];
      this.base[3 * f + 1] = glbPositions[3 * g + 1];
      this.base[3 * f + 2] = glbPositions[3 * g + 2];
    }
    // ucgenler FLAME indeksinde: UV dikislerinde normal kopmasin
    this.faces = new Uint32Array(glbIndex.length);
    for (let i = 0; i < glbIndex.length; i++) this.faces[i] = this.g2f[glbIndex[i]];

    this.tools = {};
    this.order = [];
    for (const [id, t] of Object.entries(meta.tools)) {
      const T = { ...t };
      T.idxA = Int32Array.from(t.idx);
      if (t.type === "linear") {
        T.dA = new Float32Array(t.idx.length * 3);
        t.d.forEach((v, i) => { T.dA[3 * i] = v[0] * t.scale; T.dA[3 * i + 1] = v[1] * t.scale; T.dA[3 * i + 2] = v[2] * t.scale; });
      } else {
        T.wA = Float32Array.from(t.w);
        const a = t.axis, n = Math.hypot(a[0], a[1], a[2]);
        T.ax = [a[0] / n, a[1] / n, a[2] / n];
      }
      this.tools[id] = T;
      this.order.push(id);
    }
  }

  zeroValues() {
    return Object.fromEntries(this.order.map((id) => [id, 0]));
  }

  /** FLAME koselerinin yeni konumlari */
  compute(values, out = new Float32Array(this.base.length)) {
    out.set(this.base);
    for (const id of this.order) {
      const t = this.tools[id], v = values[id] || 0;
      if (t.type !== "linear" || !v) continue;
      const I = t.idxA, D = t.dA;
      for (let i = 0; i < I.length; i++) {
        const k = 3 * I[i];
        out[k] += v * D[3 * i]; out[k + 1] += v * D[3 * i + 1]; out[k + 2] += v * D[3 * i + 2];
      }
    }
    for (const id of this.order) {
      const t = this.tools[id], v = values[id] || 0;
      if (t.type !== "rotate" || !v) continue;
      const [ax, ay, az] = t.ax, [px, py, pz] = t.pivot, rad = (v * Math.PI) / 180;
      for (let i = 0; i < t.idxA.length; i++) {
        const k = 3 * t.idxA[i], ang = rad * t.wA[i], c = Math.cos(ang), s = Math.sin(ang);
        const x = out[k] - px, y = out[k + 1] - py, z = out[k + 2] - pz;
        const dot = x * ax + y * ay + z * az;
        // Rodrigues: p c + (a x p) s + a (a.p)(1-c)
        out[k] = px + x * c + (ay * z - az * y) * s + ax * dot * (1 - c);
        out[k + 1] = py + y * c + (az * x - ax * z) * s + ay * dot * (1 - c);
        out[k + 2] = pz + z * c + (ax * y - ay * x) * s + az * dot * (1 - c);
      }
    }
    return out;
  }

  normals(P, out = new Float32Array(P.length)) {
    out.fill(0);
    const F = this.faces;
    for (let i = 0; i < F.length; i += 3) {
      const a = 3 * F[i], b = 3 * F[i + 1], c = 3 * F[i + 2];
      const e1x = P[b] - P[a], e1y = P[b + 1] - P[a + 1], e1z = P[b + 2] - P[a + 2];
      const e2x = P[c] - P[a], e2y = P[c + 1] - P[a + 1], e2z = P[c + 2] - P[a + 2];
      const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
      out[a] += nx; out[a + 1] += ny; out[a + 2] += nz;
      out[b] += nx; out[b + 1] += ny; out[b + 2] += nz;
      out[c] += nx; out[c + 1] += ny; out[c + 2] += nz;
    }
    for (let k = 0; k < out.length; k += 3) {
      const n = Math.hypot(out[k], out[k + 1], out[k + 2]) || 1;
      out[k] /= n; out[k + 1] /= n; out[k + 2] /= n;
    }
    return out;
  }

  /** FLAME dizisini GLB geometrisine yaz */
  writeGeometry(geom, P, N) {
    const pos = geom.attributes.position.array, nor = geom.attributes.normal.array, g2f = this.g2f;
    for (let g = 0; g < g2f.length; g++) {
      const f = 3 * g2f[g];
      pos[3 * g] = P[f]; pos[3 * g + 1] = P[f + 1]; pos[3 * g + 2] = P[f + 2];
      nor[3 * g] = N[f]; nor[3 * g + 1] = N[f + 1]; nor[3 * g + 2] = N[f + 2];
    }
    geom.attributes.position.needsUpdate = true;
    geom.attributes.normal.needsUpdate = true;
    geom.computeBoundingSphere();
  }

  /** kose basina yer degistirme (mm) — fark haritasi */
  displacementMm(P) {
    const out = new Float32Array(this.nF);
    for (let i = 0; i < this.nF; i++) {
      const k = 3 * i;
      out[i] = Math.hypot(P[k] - this.base[k], P[k + 1] - this.base[k + 1], P[k + 2] - this.base[k + 2]) / MM;
    }
    return out;
  }
}

// ---------------------------------------------------------------- olcumler (meta.measure kose indeksleri)
const vec = (P, i) => [P[3 * i], P[3 * i + 1], P[3 * i + 2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len = (a) => Math.hypot(a[0], a[1], a[2]);
const dist = (a, b) => len(sub(a, b)) / MM;
function angle(a, o, b) {
  const u = sub(a, o), v = sub(b, o);
  return (Math.acos(Math.max(-1, Math.min(1, (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (len(u) * len(v))))) * 180) / Math.PI;
}

/** Olcum tanimlari: cizgi (2 nokta) veya aci (3 nokta, orta = tepe) */
export const MEASURES = [
  { id: "length", name: "Burun uzunluğu", pts: ["nasion", "pronasale"], kind: "dist", views: ["right90", "left90", "right45", "left45"] },
  { id: "projection", name: "Uç çıkıklığı", pts: ["subnasale", "pronasale"], kind: "dist", views: ["right90", "left90", "bottom"] },
  { id: "nasofrontal", name: "Nazofrontal açı", pts: ["glabella", "nasion", "pronasale"], kind: "angle", views: ["right90", "left90"] },
  { id: "nasolabial", name: "Nazolabial açı", pts: ["columella_tan", "subnasale", "labrale_sup"], kind: "angle", views: ["right90", "left90"] },
  { id: "alar", name: "Kanat genişliği", pts: ["alar_l", "alar_r"], kind: "dist", views: ["front", "bottom", "right45", "left45"] },
  { id: "tip", name: "Uç genişliği", pts: ["tip_l", "tip_r"], kind: "dist", views: ["front", "bottom"] },
];

export function measureAll(P, mv) {
  const out = {};
  for (const m of MEASURES) {
    if (!m.pts.every((k) => mv[k] !== undefined)) continue;
    const p = m.pts.map((k) => vec(P, mv[k]));
    out[m.id] = m.kind === "dist" ? dist(p[0], p[1]) : angle(p[0], p[1], p[2]);
  }
  return out;
}
export const measurePoint = vec;
