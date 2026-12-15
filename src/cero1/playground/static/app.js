// Cero-1-ttSQL playground. Talks only to its own backend on 127.0.0.1.
// Every value from a database or the model is placed with textContent, never as HTML.

const $ = (id) => document.getElementById(id);

function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") el.className = value;
    else if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else el.setAttribute(key, value);
  }
  for (const child of children.flat()) {
    if (child == null || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  let data = null;
  try { data = await res.json(); } catch { /* not JSON */ }
  if (!res.ok) throw new Error((data && data.error) || `Request failed (${res.status}).`);
  return data;
}

const postJSON = (path, body) =>
  api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

const state = { databases: [], current: null, selection: 0 };

// Model server status
async function refreshStatus() {
  const box = $("status");
  try {
    const s = await api("/api/status");
    box.classList.toggle("up", s.reachable);
    $("status-text").textContent = s.reachable ? `${s.model || "model"} ready` : "Model server not running";
    box.title = s.server;
  } catch {
    box.classList.remove("up");
    $("status-text").textContent = "Playground backend stopped";
  }
}

// Databases and schema
function renderDatabases() {
  const list = $("dbs");
  list.replaceChildren(
    ...state.databases.map((db) =>
      h("li", {},
        h("button", { type: "button", "aria-current": String(db.id === state.current), onclick: () => selectDatabase(db.id) },
          h("span", { class: "name" }, h("span", {}, db.title), h("span", { class: "kind" }, db.kind === "upload" ? "copy" : db.kind)),
          db.about ? h("span", { class: "about" }, db.about) : null)))
  );
}

async function loadDatabases(selectId) {
  state.databases = await api("/api/databases");
  const pick = selectId || (state.databases[0] && state.databases[0].id);
  if (pick) await selectDatabase(pick);
  else renderDatabases();
}

async function selectDatabase(id) {
  const selection = ++state.selection;
  state.current = id;
  $("ask").disabled = false;
  $("run").disabled = false;
  renderDatabases();
  const db = state.databases.find((d) => d.id === id);
  $("chips").replaceChildren(
    ...(db ? db.questions : []).map((q) =>
      h("button", { type: "button", onclick: () => { $("question").value = q; $("question").focus(); } }, q))
  );
  clearAnswer();
  setSql("");
  clearRows();
  const box = $("schema");
  $("schema-count").textContent = "";
  box.replaceChildren(h("p", { class: "busy" }, "Reading the schema"));
  try {
    const schema = await api(`/api/schema?id=${encodeURIComponent(id)}`);
    if (selection !== state.selection) return;
    $("schema-count").textContent = `${schema.tables.length} ${schema.tables.length === 1 ? "table" : "tables"}`;
    box.replaceChildren(...schema.tables.map(renderTable));
  } catch (err) {
    if (selection !== state.selection) return;
    box.replaceChildren(h("p", { class: "error" }, err.message));
  }
}

function renderTable(t) {
  const rows = t.rows == null ? "" : `${t.rows.toLocaleString("en-US")} rows`;
  return h("details", {},
    h("summary", {}, h("span", { class: "tname" }, t.kind === "view" ? `${t.name} (view)` : t.name), h("span", { class: "rows" }, rows)),
    h("ul", {},
      ...t.columns.map((c) =>
        h("li", {},
          h("span", { class: "col" }, c.name),
          c.type ? h("span", {}, c.type.toLowerCase()) : null,
          c.pk ? h("span", { class: "key" }, "key") : null,
          c.references ? h("span", { class: "ref" }, `→ ${c.references}`) : null))));
}

async function openFile(file) {
  const box = $("schema");
  box.replaceChildren(h("p", { class: "busy" }, `Opening ${file.name}`));
  try {
    const db = await api("/api/open", {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream", "X-File-Name": encodeURIComponent(file.name) },
      body: file,
    });
    await loadDatabases(db.id);
  } catch (err) {
    box.replaceChildren(h("p", { class: "error" }, err.message));
  }
}

// Ask
function clearAnswer() {
  $("answer").replaceChildren(h("p", { class: "quiet" }, "Ask a question. The answer shows the plan and the query."));
}

function metaLine(r) {
  const parts = [];
  if (r.prompt_tokens != null) parts.push(`${r.prompt_tokens.toLocaleString("en-US")} prompt tokens`);
  if (r.prefill_ms != null) parts.push(`prefill ${Math.round(r.prefill_ms)} ms`);
  if (r.decode_ms != null) parts.push(`decode ${Math.round(r.decode_ms)} ms`);
  if (r.cache_hit) parts.push("schema cached");
  return parts.length ? h("div", { class: "meta" }, parts.join("  ·  ")) : null;
}

async function ask() {
  const question = $("question").value.trim();
  if (!state.current || !question) { $("question").focus(); return; }
  const button = $("ask");
  const selection = state.selection;
  button.disabled = true;
  $("answer").replaceChildren(h("p", { class: "busy" }, "Asking Cero-1-ttSQL"));
  try {
    const r = await postJSON("/api/ask", { id: state.current, question, notes: $("notes").value });
    if (selection !== state.selection) return;
    if (r.kind === "sql") {
      $("answer").replaceChildren(
        h("div", { class: "answer-block" }, h("div", { class: "label" }, "Plan"), h("p", {}, r.comment || "No plan comment.")),
        metaLine(r));
      setSql(r.sql);
      await run();
    } else if (r.kind === "unanswerable") {
      $("answer").replaceChildren(
        h("div", { class: "answer-block refusal" }, h("div", { class: "label" }, "The schema cannot answer this"), h("p", {}, r.reason)),
        metaLine(r));
      setSql("");
      clearRows();
    } else {
      $("answer").replaceChildren(
        h("div", { class: "answer-block refusal" }, h("div", { class: "label" }, "The reply did not parse"), h("pre", {}, r.raw_text || r.reason || "")),
        metaLine(r));
      setSql(r.sql || "");
      clearRows();
    }
  } catch (err) {
    if (selection === state.selection) $("answer").replaceChildren(h("p", { class: "error" }, err.message));
  } finally {
    if (selection === state.selection) button.disabled = false;
  }
}

// Run
function setSql(text) {
  $("sql").value = text;
  fitSql();
}

function fitSql() {
  const lines = $("sql").value.split("\n").length;
  $("sql").rows = Math.min(Math.max(lines + 1, 6), 24);
}

function clearRows() {
  $("rows-meta").textContent = "";
  $("rows").replaceChildren(h("p", { class: "quiet" }, "Run a query to see its rows."));
}

function cell(value) {
  if (value === null) return h("td", { class: "null" }, "NULL");
  if (typeof value === "number") return h("td", { class: "num" }, String(value));
  return h("td", {}, String(value));
}

async function run() {
  const sql = $("sql").value;
  if (!state.current || !sql.trim()) { $("sql").focus(); return; }
  const button = $("run");
  const selection = state.selection;
  button.disabled = true;
  $("rows-meta").textContent = "";
  $("rows").replaceChildren(h("p", { class: "busy" }, "Running"));
  try {
    const r = await postJSON("/api/run", { id: state.current, sql });
    if (selection !== state.selection) return;
    const n = r.rows.length;
    $("rows-meta").textContent = `${r.truncated ? `first ${n.toLocaleString("en-US")}` : n.toLocaleString("en-US")} ${n === 1 ? "row" : "rows"}  ·  ${r.ms} ms`;
    if (!r.columns.length) {
      $("rows").replaceChildren(h("p", { class: "quiet" }, "The query returned no columns."));
      return;
    }
    const numeric = r.columns.map((_, i) => r.rows.some((row) => typeof row[i] === "number")
      && r.rows.every((row) => row[i] === null || typeof row[i] === "number"));
    $("rows").replaceChildren(
      h("div", { class: "table-wrap" },
        h("table", {},
          h("thead", {}, h("tr", {}, ...r.columns.map((c, i) => h("th", numeric[i] ? { class: "num" } : {}, c)))),
          h("tbody", {}, ...r.rows.map((row) => h("tr", {}, ...row.map(cell)))))));
  } catch (err) {
    if (selection === state.selection) $("rows").replaceChildren(h("p", { class: "error" }, err.message));
  } finally {
    if (selection === state.selection) button.disabled = false;
  }
}

// Wiring
const submitOnCtrlEnter = (fn) => (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); fn(); }
};

$("ask").addEventListener("click", ask);
$("run").addEventListener("click", run);
$("question").addEventListener("keydown", submitOnCtrlEnter(ask));
$("sql").addEventListener("keydown", submitOnCtrlEnter(run));
$("sql").addEventListener("input", fitSql);
$("open-file").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (file) openFile(file);
});

// Check the model server every 30 s while the page is in view; each check is one line in its log.
refreshStatus();
setInterval(() => { if (!document.hidden) refreshStatus(); }, 30000);
document.addEventListener("visibilitychange", () => { if (!document.hidden) refreshStatus(); });
loadDatabases().catch((err) => $("schema").replaceChildren(h("p", { class: "error" }, err.message)));
