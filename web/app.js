const S = { token: localStorage.getItem("tok"), user: null, sel: null, timer: null };
const $ = (q) => document.querySelector(q);
const STATUS = { analyzing: "аналіз", analyzed: "сегментовано", recommended: "рекомендація", concluded: "рішення",
  delayed: "затримка", failed: "помилка" };
const LOC = { cavity: "порожнина серця", myocardium: "міокард", pericardium: "перикард", extracardiac: "поза серцем" };
const TACT = { emergency_surgery: "Екстрене втручання", urgent_removal: "Невідкладне видалення",
  planned_removal: "Планове видалення", observation: "Спостереження", no_cardiac_fb: "Без сторонніх тіл у серці" };

async function api(path, opt = {}) {
  const r = await fetch("/api/v1" + path, { ...opt, headers: { "Content-Type": "application/json",
    ...(S.token ? { Authorization: "Bearer " + S.token } : {}) } });
  if (r.status === 401) { logout(); throw new Error("401"); }
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.detail || r.status);
  return body;
}
function logout() { localStorage.removeItem("tok"); S.token = null; show(); }
async function show() {
  if (!S.token) { $("#login").classList.remove("hidden"); $("#app").classList.add("hidden"); return; }
  S.user = await api("/identity/me");
  $("#who").textContent = `${S.user.full_name} · ${S.user.institution.name}`;
  $("#login").classList.add("hidden"); $("#app").classList.remove("hidden");
  view("cases");
}
$("#loginForm").onsubmit = async (e) => {
  e.preventDefault(); const f = new FormData(e.target);
  try { const t = await api("/identity/token", { method: "POST", body: JSON.stringify(Object.fromEntries(f)) });
    S.token = t.access_token; localStorage.setItem("tok", S.token); show(); }
  catch (err) { $("#loginErr").textContent = "Невірні дані входу"; }
};
$("#logout").onclick = logout;
document.querySelectorAll("nav a").forEach(a => a.onclick = () => view(a.dataset.view));
function view(v) {
  document.querySelectorAll("nav a").forEach(a => a.classList.toggle("active", a.dataset.view === v));
  document.querySelectorAll("main section").forEach(s => s.classList.toggle("hidden", s.id !== "view-" + v));
  ({ cases: loadCases, pacs: loadPacs, education: loadEdu, synthesis: () => {} })[v]();
}
async function loadCases() {
  const rows = await api("/registry/cases");
  $("#caseTable tbody").innerHTML = rows.map(c => `<tr data-id="${c.id}" class="${c.id === S.sel ? "sel" : ""}">
    <td>${c.pseudo_id}<div class="small muted">${c.study_date}</div></td>
    <td><span class="st ${c.status}">${STATUS[c.status] || c.status}</span></td>
    <td>${c.n_foreign_bodies ?? "—"}</td><td>${c.latency_s ?? "—"}</td></tr>`).join("");
  document.querySelectorAll("#caseTable tbody tr").forEach(tr => tr.onclick = () => openCase(tr.dataset.id));
  if (S.sel) openCase(S.sel, true);
  clearTimeout(S.timer);
  if (rows.some(c => c.status === "analyzing" || c.status === "analyzed")) S.timer = setTimeout(loadCases, 2000);
}
$("#refresh").onclick = loadCases;
function bar(v) { const c = v >= .7 ? "var(--red)" : v >= .4 ? "var(--amb)" : "var(--grn)";
  return `<div class="b"><i style="width:${Math.round(v * 100)}%;background:${c}"></i></div><b>${v.toFixed(2)}</b>`; }
async function openCase(id, quiet) {
  S.sel = id;
  document.querySelectorAll("#caseTable tbody tr").forEach(tr => tr.classList.toggle("sel", tr.dataset.id === id));
  const c = await api("/registry/cases/" + id);
  const ev = await api(`/registry/cases/${id}/events`);
  const recs = c.status === "analyzing" ? [] : await api("/decision/recommendations?case_id=" + id);
  const r = recs[0];
  const img = c.findings ? `<img src="/api/v1/registry/cases/${id}/preview?token=${S.token}">` : `<div class="muted" style="width:300px">Аналіз триває…</div>`;
  const feats = (r ? r.features : []).map(f => `<tr><td>${f.kind === "bullet" ? "куля" : "уламок"}, ${f.volume_mm3} мм³</td>
    <td>${LOC[f.location]}</td><td>${f.dist_cavity_mm}</td><td>${f.dist_heart_mm}</td></tr>`).join("");
  let review = "";
  if (r && r.status === "awaiting_review" && ["radiologist", "surgeon"].includes(S.user.role)) {
    review = `<div class="actions"><button class="ok" id="acc">Підтвердити</button>
      <select id="ovT">${Object.entries(TACT).map(([k, v]) => `<option value="${k}">${v}</option>`).join("")}</select>
      <button id="ov">Змінити тактику</button><span id="revErr" class="err"></span></div>`;
  } else if (r && r.decided_by) {
    review = `<p class="small">Рішення: <b>${TACT[r.decided_tactic]}</b> · ${r.decided_by} · ${new Date(r.decided_at).toLocaleString("uk")}</p>`;
  }
  $("#caseDetail").innerHTML = `<div class="top">${img}<div style="flex:1">
    <div class="kv"><span>Кейс</span><b>${c.pseudo_id}</b><span>Статус</span><span><span class="st ${c.status}">${STATUS[c.status]}</span></span>
    <span>Дослідження</span><span>${c.description}</span><span>Час до рекомендації</span><span>${c.latency_s ?? "—"} с (ціль ≤ 60 с)</span></div>
    ${r ? `<div class="risk"><span style="width:140px">Ризик міграції</span>${bar(r.risk_migration)}</div>
    <div class="risk"><span style="width:140px">Ризик тампонади</span>${bar(r.risk_tamponade)}</div>
    <div class="small muted">Випіт у перикарді: ${r.effusion_ml} мл</div>
    <div class="tactic"><b>${r.tactic_text}</b></div><ul class="rules">${r.rules.map(x => `<li>${x}</li>`).join("")}</ul>${review}` : ""}
    </div></div>
    <div class="legend"><i style="background:#e34"></i>порожнини<i style="background:#3c5"></i>міокард<i style="background:#38f"></i>випіт<i style="background:#fd0"></i>стороннє тіло</div>
    ${feats ? `<table style="margin-top:10px"><thead><tr><th>Тіло</th><th>Локалізація</th><th>До порожнини, мм</th><th>До серця, мм</th></tr></thead><tbody>${feats}</tbody></table>` : ""}
    <div class="timeline">${ev.map(e => `${new Date(e.at).toLocaleTimeString("uk")} — ${e.kind}`).join("<br>")}</div>`;
  if ($("#acc")) {
    const send = async (body) => { try { await api(`/decision/recommendations/${r.id}/review`, { method: "POST", body: JSON.stringify(body) }); loadCases(); }
      catch (e) { $("#revErr").textContent = e.message; } };
    $("#acc").onclick = () => send({ action: "accept" });
    $("#ov").onclick = () => send({ action: "override", tactic: $("#ovT").value });
  }
}
async function loadPacs() {
  const rows = await api("/registry/pacs/studies");
  $("#pacsTable tbody").innerHTML = rows.map(s => `<tr><td>${s.patient}</td><td>${s.study_date}</td><td>${s.description}</td>
    <td>${s.imported ? '<span class="muted">імпортовано</span>' : `<button class="primary" data-uid="${s.study_uid}">Аналізувати</button>`}</td></tr>`).join("");
  document.querySelectorAll("#pacsTable button").forEach(b => b.onclick = async () => {
    b.disabled = true; const c = await api("/registry/cases", { method: "POST", body: JSON.stringify({ study_uid: b.dataset.uid }) });
    S.sel = c.id; view("cases"); });
}
async function loadEdu() {
  const rows = await api("/education/cases");
  $("#eduGrid").innerHTML = rows.map(c => `<div class="card">${c.has_preview ? `<img src="/api/v1/education/cases/${c.id}/preview?token=${S.token}">` : ""}
    <div class="small">${c.source === "synthetic" ? "Синтетичний" : "Клінічний (анонімізований)"}</div></div>`).join("") || '<p class="muted">Немає кейсів</p>';
}
$("#synRun").onclick = async () => {
  const j = await api("/synthesis/jobs", { method: "POST", body: JSON.stringify({ count: +$("#synCount").value }) });
  $("#synOut").textContent = JSON.stringify(j, null, 2);
};
show().catch(() => logout());
