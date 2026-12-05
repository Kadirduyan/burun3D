// 6 gorunum oncesi/sonrasi pafta: PNG ve tek sayfa PDF (harici kutuphane yok; JPEG dogrudan gomulur).
import { STD_VIEWS } from "./viewer.js";
import { MEASURES, fmtValue } from "./tools.js";

const nf = (v, d = 1) => v.toFixed(d).replace(".", ",");

export function buildPafta(viewer, info) {
  const T = 420, pad = 24, headH = 96, labelH = 30, rowGap = 10;
  const tableH = 230;
  const W = pad * 2 + T * 6 + 5 * 8;
  const H = headH + (labelH + T) * 2 + rowGap + tableH + pad;
  const tiles = viewer.renderViews(T);
  const c = document.createElement("canvas");
  c.width = W; c.height = H;
  const g = c.getContext("2d");
  g.fillStyle = "#fff"; g.fillRect(0, 0, W, H);
  g.fillStyle = "#0d4a5e"; g.fillRect(0, 0, W, 70);
  g.fillStyle = "#fff";
  g.font = "600 30px Segoe UI, system-ui, sans-serif";
  g.fillText(`Burun3D — Burun simülasyonu paftası · ${info.personLabel}`, pad, 45);
  g.font = "16px Segoe UI, system-ui, sans-serif";
  const right = `${info.date} · oturum ${info.session}`;
  g.fillText(right, W - pad - g.measureText(right).width, 45);

  const rows = [["before", "Öncesi", "#0d4a5e"], ["after", "Sonrası", "#0e8a6d"]];
  rows.forEach(([k, lab, col], ri) => {
    const y = headH + ri * (labelH + T + rowGap);
    STD_VIEWS.forEach((v, i) => {
      const x = pad + i * (T + 8);
      g.fillStyle = col;
      g.font = "600 17px Segoe UI, system-ui, sans-serif";
      g.fillText(`${lab} · ${v.label}`, x + 4, y + 20);
      g.drawImage(tiles[v.id][k], x, y + labelH, T, T);
      g.strokeStyle = "#dbe3e6"; g.lineWidth = 1;
      g.strokeRect(x + 0.5, y + labelH + 0.5, T - 1, T - 1);
    });
  });

  // degisiklikler + olcumler tablosu
  const ty = headH + (labelH + T) * 2 + rowGap + 20;
  g.fillStyle = "#12303d";
  g.font = "600 19px Segoe UI, system-ui, sans-serif";
  g.fillText("Uygulanan değişiklikler", pad, ty);
  g.fillText("Ölçümler (öncesi → sonrası)", pad + W / 2, ty);
  g.font = "16px Segoe UI, system-ui, sans-serif";
  const changed = info.tools.filter((t) => Math.abs(info.values[t.id] || 0) > 1e-9);
  if (!changed.length) g.fillText("Değişiklik yok (yalnız kişiye özgü model).", pad, ty + 30);
  changed.forEach((t, i) => {
    const col = Math.floor(i / 6), row = i % 6;
    g.fillText(`${t.name}: ${fmtValue(info.values[t.id], t.unit)}`, pad + col * 330, ty + 30 + row * 26);
  });
  MEASURES.forEach((m, i) => {
    const b = info.measureBefore[m.id], a = info.measureAfter[m.id];
    if (b === undefined) return;
    const u = m.kind === "dist" ? " mm" : "°";
    const d = a - b;
    const col = Math.floor(i / 6), row = i % 6;
    g.fillText(`${m.name}: ${nf(b)}${u} → ${nf(a)}${u}  (${d >= 0 ? "+" : "−"}${nf(Math.abs(d))})`,
      pad + W / 2 + col * 420, ty + 30 + row * 26);
  });
  g.fillStyle = "#5d7580";
  g.font = "13px Segoe UI, system-ui, sans-serif";
  g.fillText("Mutlak ölçek göz bebekleri arası ~63 mm varsayımıyla kalibre edilmiştir. Simülasyondur; cerrahi sonucu garanti etmez.",
    pad, H - 12);
  return c;
}

const enc = new TextEncoder();

/** Tek sayfa A4 yatay PDF, JPEG goruntu (DCTDecode) */
export async function canvasToPdf(canvas) {
  const jpegBlob = await new Promise((r) => canvas.toBlob(r, "image/jpeg", 0.92));
  const jpeg = new Uint8Array(await jpegBlob.arrayBuffer());
  const PW = 842, PH = 595, m = 18;
  const s = Math.min((PW - 2 * m) / canvas.width, (PH - 2 * m) / canvas.height);
  const iw = canvas.width * s, ih = canvas.height * s, ix = (PW - iw) / 2, iy = (PH - ih) / 2;
  const content = `q ${iw.toFixed(2)} 0 0 ${ih.toFixed(2)} ${ix.toFixed(2)} ${iy.toFixed(2)} cm /Im0 Do Q`;
  const parts = [];
  const offsets = [];
  let pos = 0;
  const push = (x) => { const b = typeof x === "string" ? enc.encode(x) : x; parts.push(b); pos += b.length; };
  push("%PDF-1.4\n");
  push(new Uint8Array([37, 0xe2, 0xe3, 0xcf, 0xd3, 10]));   // ikili dosya isareti
  const obj = (n, body) => { offsets[n] = pos; push(`${n} 0 obj\n`); body(); push("\nendobj\n"); };
  obj(1, () => push("<< /Type /Catalog /Pages 2 0 R >>"));
  obj(2, () => push("<< /Type /Pages /Kids [3 0 R] /Count 1 >>"));
  obj(3, () => push(`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${PW} ${PH}] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>`));
  obj(4, () => {
    push(`<< /Type /XObject /Subtype /Image /Width ${canvas.width} /Height ${canvas.height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${jpeg.length} >>\nstream\n`);
    push(jpeg);
    push("\nendstream");
  });
  obj(5, () => push(`<< /Length ${content.length} >>\nstream\n${content}\nendstream`));
  const xref = pos;
  let x = "xref\n0 6\n0000000000 65535 f \n";
  for (let i = 1; i <= 5; i++) x += `${String(offsets[i]).padStart(10, "0")} 00000 n \n`;
  push(x + `trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`);
  return new Blob(parts, { type: "application/pdf" });
}

export function download(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 2000);
}
