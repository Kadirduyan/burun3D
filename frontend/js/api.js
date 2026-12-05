// Sunucu ile konusma. Sunucu yalniz 127.0.0.1'de calisir; fotograflar bu makineden cikmaz (KVKK).

export const VIEWS = ["front", "right45", "left45", "right90", "left90"];
export const REQUIRED = ["front", "right45", "left45"];

async function asJson(res) {
  let body = null;
  try { body = await res.json(); } catch { /* bos govde */ }
  if (!res.ok && res.status !== 422) {
    const msg = body && body.detail ? (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)) : res.statusText;
    throw new Error(msg || `Sunucu hatası (${res.status})`);
  }
  return { status: res.status, body };
}

export async function health() {
  return (await asJson(await fetch("/api/health"))).body;
}

/** Adsiz fotograflari gorunumlere dagitir: [{index, view, yaw, note, duplicate}] */
export async function assign(files) {
  const fd = new FormData();
  files.forEach((f) => fd.append("files", f, f.name));
  return (await asJson(await fetch("/api/assign", { method: "POST", body: fd }))).body;
}

export async function check(photos) {
  const fd = new FormData();
  for (const v of VIEWS) if (photos[v]) fd.append(v, photos[v], photos[v].name);
  return (await asJson(await fetch("/api/check", { method: "POST", body: fd }))).body;
}

/** 200 -> {job, queue_position, check}; 422 -> {detail, check} */
export async function createJob(person, photos, video, force) {
  const fd = new FormData();
  fd.append("person", person);
  fd.append("force", force ? "true" : "false");
  for (const v of VIEWS) if (photos[v]) fd.append(v, photos[v], photos[v].name);
  if (video) fd.append("video", video, video.name);
  return asJson(await fetch("/api/jobs", { method: "POST", body: fd }));
}

export async function getJob(id) {
  return (await asJson(await fetch(`/api/jobs/${encodeURIComponent(id)}`))).body;
}

export async function listModels() {
  return (await asJson(await fetch("/api/models"))).body;
}

export const sessionUrl = (session, file) =>
  `/api/sessions/${session.split("/").map(encodeURIComponent).join("/")}/${file}`;

export async function sessionJson(session, file) {
  const r = await fetch(sessionUrl(session, file));
  if (!r.ok) throw new Error(`${file} okunamadı (${r.status})`);
  return r.json();
}
