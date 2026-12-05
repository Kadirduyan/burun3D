// Yukleme alanlari: etiketli 3 zorunlu + 2 profil + video; ornek poz cizimi; uyari listesi.
export const ZONES = [
  { id: "front", title: "Ön (0°)", req: true, yaw: 0, hint: "Kameraya düz bakın, saçlar alında olmasın." },
  { id: "right45", title: "Sağ çapraz (+45°)", req: true, yaw: 45, hint: "Başınızı çevirin; burun fotoğrafın sağına baksın." },
  { id: "left45", title: "Sol çapraz (−45°)", req: true, yaw: -45, hint: "Başınızı çevirin; burun fotoğrafın soluna baksın." },
  { id: "right90", title: "Sağ profil (+90°)", req: false, yaw: 90, hint: "İsteğe bağlı. Tam yandan; burun sağa." },
  { id: "left90", title: "Sol profil (−90°)", req: false, yaw: -90, hint: "İsteğe bağlı. Tam yandan; burun sola." },
  { id: "video", title: "Video (5–10 sn)", req: false, yaw: null, hint: "İsteğe bağlı. Başınızı yavaşça sağdan sola çevirin." },
];

/** Ornek poz cizimi: +yaw = burun cizimin sagina bakar */
export function poseSvg(yaw) {
  if (yaw === null) {
    return `<svg viewBox="0 0 100 100" aria-hidden="true"><rect x="14" y="30" width="54" height="40" rx="8" fill="none" stroke="#0d4a5e" stroke-width="4"/>
      <path d="M68 44 L86 34 V66 L68 56 Z" fill="none" stroke="#0d4a5e" stroke-width="4" stroke-linejoin="round"/>
      <path d="M30 80 q20 10 40 0" stroke="#0e8a6d" stroke-width="3" fill="none" marker-end="url(#a)"/>
      <defs><marker id="a" markerWidth="6" markerHeight="6" refX="3" refY="3" orient="auto"><path d="M0 0 L6 3 L0 6Z" fill="#0e8a6d"/></marker></defs></svg>`;
  }
  const s = Math.sin((yaw * Math.PI) / 180), c = Math.cos((yaw * Math.PI) / 180);
  const sign = yaw > 0 ? 1 : yaw < 0 ? -1 : 0;
  const eyes = [-1, 1].map((e) => {
    const x = 50 + 13 * e * c + 16 * s;
    const vis = e * sign >= 0 || Math.abs(yaw) < 80;
    return vis && Math.abs(x - 50) < 31 ? `<ellipse cx="${x.toFixed(1)}" cy="46" rx="${(4 * Math.max(c, 0.35)).toFixed(1)}" ry="3" fill="#0d4a5e"/>` : "";
  }).join("");
  const nx = 50 + 26 * s;
  const tip = nx + 9 * sign;
  const nose = sign === 0
    ? `<path d="M50 48 L46 63 Q50 66 54 63" fill="none" stroke="#0d4a5e" stroke-width="2.5" stroke-linecap="round"/>`
    : `<path d="M${(nx - 4 * sign).toFixed(1)} 46 L${tip.toFixed(1)} 62 L${(nx - 2 * sign).toFixed(1)} 64" fill="none" stroke="#0d4a5e" stroke-width="2.5" stroke-linejoin="round"/>`;
  const earX = 50 - 27 * s;
  const ear = Math.abs(yaw) > 20 ? `<ellipse cx="${earX.toFixed(1)}" cy="50" rx="4" ry="7" fill="#f3d8c7" stroke="#0d4a5e" stroke-width="2"/>` : "";
  const mouthX = 50 + 18 * s;
  return `<svg viewBox="0 0 100 100" aria-hidden="true">
    <path d="M22 26 Q50 2 78 26" fill="#5b4636" opacity=".85"/>
    <ellipse cx="50" cy="50" rx="30" ry="38" fill="#f6e2d4" stroke="#0d4a5e" stroke-width="2.5"/>
    ${ear}${eyes}${nose}
    <path d="M${(mouthX - 7).toFixed(1)} 74 Q${mouthX.toFixed(1)} 78 ${(mouthX + 7).toFixed(1)} 74" fill="none" stroke="#b0504a" stroke-width="2.5" stroke-linecap="round"/>
  </svg>`;
}

export function renderZones(container, person, handlers) {
  container.innerHTML = "";
  for (const z of ZONES) {
    const el = document.createElement("label");
    el.className = "zone" + (z.req ? " req" : "");
    el.dataset.zone = z.id;
    const file = z.id === "video" ? person.video : person.files[z.id];
    const chk = z.id === "video" ? null : person.check?.views?.[z.id];
    const msgs = [];
    if (z.id === "video" && file) msgs.push({ level: "ok", message: `${file.name} — kareler sunucuda seçilecek.` });
    if (chk) {
      if (!chk.warnings.length) msgs.push({ level: "ok", message: "Uygun" });
      for (const w of chk.warnings) msgs.push(w);
    }
    if (person.assignNotes?.[z.id]) msgs.push({ level: "ok", message: person.assignNotes[z.id] });
    if (file) el.classList.add("filled");
    if (msgs.some((m) => m.level === "error")) el.classList.add("bad");
    else if (msgs.some((m) => m.level === "warn")) el.classList.add("warned");
    const pic = file
      ? z.id === "video"
        ? `<video src="${person.urls[z.id]}" muted playsinline></video>`
        : `<img src="${person.urls[z.id]}" alt="${z.title}">`
      : poseSvg(z.yaw);
    el.innerHTML = `
      <span class="tag">${z.req ? "Zorunlu" : "İsteğe bağlı"}</span>
      <h3>${z.title}</h3>
      <div class="pic">${pic}</div>
      <div class="hint">${file ? "Değiştirmek için tıklayın veya bırakın" : z.hint}</div>
      <ul class="msgs">${msgs.map((m) => `<li class="${m.level}">${escapeHtml(m.message)}</li>`).join("")}</ul>
      <input type="file" hidden accept="${z.id === "video" ? "video/*" : "image/*"}">
      ${file ? `<button class="btn clear" type="button">Kaldır</button>` : ""}`;
    const input = el.querySelector("input");
    input.addEventListener("change", () => input.files[0] && handlers.onFile(z.id, input.files[0]));
    el.querySelector(".clear")?.addEventListener("click", (e) => { e.preventDefault(); handlers.onClear(z.id); });
    el.addEventListener("dragover", (e) => { e.preventDefault(); el.classList.add("over"); });
    el.addEventListener("dragleave", () => el.classList.remove("over"));
    el.addEventListener("drop", (e) => {
      e.preventDefault(); e.stopPropagation();
      el.classList.remove("over");
      const f = e.dataTransfer.files[0];
      if (f) handlers.onFile(z.id, f);
    });
    container.appendChild(el);
  }
}

export function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
