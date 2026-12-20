// ROSpider demo view: state polling, the control dock, the sidebar and the main view.
// Same endpoints as web/demo.html: GET /state, /camera.jpg, /depth.jpg; POST /cmd, /mode, /estop.
import { $, icon, toast, ask, dialogOpen, pulse, enter, morph, reduced } from "./ui.js";

const STALE = 2.0;
const LEVELS = { 1: 0.4, 2: 0.7, 3: 1.0 };
const BATT = { full: 12.6, empty: 10.2, warn: 11.1, bad: 10.8 };   // 3S pack, V
const TILT = { warn: 15, bad: 25 };
const TEMP = { warn: 60, bad: 68 };
const LAG = { warn: 200, bad: 400 };
const NEAR = { bad: 0.25, warn: 0.45 };
const SHOW_NEAR = false;   // nearest-obstacle dot on the lidar, off as on web/demo.html (12/06: no avoidance yet)
const SELF_R = 0.15;       // m: the lidar sees the robot's own legs at 11-12 cm, ignored
const MODE = { unknown: "모름", limp: "힘 빠짐", standing: "일어서는 중", stand: "기본자세", settling: "멈추는 중",
               walk_flat: "강화학습 보행", walk_stairs: "계단 보행", walk_gait: "룰베이스 보행" };
const SHORT_WHY = { "우리 보드 드라이버(hw:=rsp, 읽기 전용 아님)에서만": "읽기 전용 모드", "보행 중: 먼저 기본자세": "기본자세 먼저",
                    "정책(policy_dir)이 없어 기본자세를 모름": "정책 없음", "보행 정책이 없음(policy_dir)": "정책 없음",
                    "보행 노드가 없음": "보행 노드 없음", "먼저 기본자세": "기본자세 먼저",
                    "새 보행 정책이 없음(gait_policy_dir)": "정책 없음", "이미 새 보행": "활성", "이미 평지 보행": "활성" };
const FEED = { cam: "팔 카메라", depth: "깊이", lidar: "라이다" };
const SLOT = { a: "depth", b: "lidar" };   // each sidebar slot's own feed

const store = { get: (k, d) => { try { return localStorage.getItem(k) ?? d; } catch (e) { return d; } },
                set: (k, v) => { try { localStorage.setItem(k, v); } catch (e) {} } };
let S = null, lastOk = 0, rtt = null, speed = 2, fails = 0, wasLost = false, prevMode = null;
let limits = [-0.10, 0.18, 0.08, 0.5];
let tab = store.get("rsp.tab", "sense"), folded = store.get("rsp.fold", "0") === "1", main = "cam";
// a link can open a given view: ?tab=legs|diag|log|sense &main=depth|lidar &fold=1|0
const Q = new URLSearchParams(location.search);
if (["sense", "legs", "diag", "log"].includes(Q.get("tab"))) tab = Q.get("tab");
if (["depth", "lidar"].includes(Q.get("main"))) main = Q.get("main");
if (Q.has("fold")) folded = Q.get("fold") === "1";

const fresh = (a) => a !== undefined && a !== null && a <= STALE;
const m = (v) => v === null || v === undefined ? "—" : (v < 1 ? `${Math.round(v * 100)} cm` : `${v.toFixed(2)} m`);
const narrow = () => window.matchMedia("(max-width: 999px)").matches;
const sideShows = (t) => (!folded || narrow()) && tab === t;
const isWalking = () => !!S && !!S.ctl && S.ctl.mode.startsWith("walk");
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ================================================================== state
async function poll() {
  const t0 = performance.now();
  try {
    const r = await fetch("/state", { cache: "no-store" });
    S = await r.json(); lastOk = performance.now(); fails = 0;
    const d = lastOk - t0; rtt = rtt === null ? d : 0.7 * rtt + 0.3 * d;
    if (S.limits) limits = S.limits;
    $("boot").classList.add("gone");
    if (wasLost) { wasLost = false; $("lost").hidden = true; toast("로봇과 다시 연결됐습니다", "ok"); }
    render();
  } catch (e) { fails++; renderLink(); }
  setTimeout(poll, 200);
}
function renderLink() {
  if (!S) { $("boot-s").textContent = fails > 3 ? `로봇에 연결할 수 없습니다 · 다시 시도하는 중 (${fails})` : "로봇에 연결하는 중"; return; }
  const gone = performance.now() - lastOk;
  if (gone < 1500) return;
  wasLost = true;
  $("lost").hidden = false; $("lost-s").textContent = `· ${Math.floor(gone / 1000)}초째`;
  $("link").textContent = "끊김"; $("link-dot").className = "dot bad"; $("c-link").className = "seg bad";
  $("hint").innerHTML = `<b class="bad">연결 끊김</b><span class="mut">— 로봇은 0.5초 뒤 스스로 멈춥니다</span>`;
}
setInterval(renderLink, 500);

function alertsFrom() {
  const a = S.age || {}, out = [];
  if (S.estop) out.push(["bad", "비상 정지 중 · 토크 해제", "STOP을 다시 눌러 해제한 뒤, 로봇을 받치고 기본자세."]);
  const b = S.battery;
  if (b && fresh(a.battery)) {
    if (b.v < BATT.bad) out.push(["bad", `배터리 부족 ${b.v.toFixed(1)} V`, "바로 멈추고 충전하세요."]);
    else if (b.v < BATT.warn) out.push(["warn", `배터리 낮음 ${b.v.toFixed(1)} V`, "곧 충전이 필요합니다. 계단·경사는 피하세요."]);
  } else out.push(["warn", "배터리 값이 안 들어옴", "보드 드라이버를 확인하세요."]);
  if (rtt !== null && rtt > LAG.warn) out.push([rtt > LAG.bad ? "bad" : "warn", `통신 지연 ${rtt.toFixed(0)} ms`, "천천히(속도 1) 움직이세요."]);
  if (!fresh(a.imu)) out.push(["warn", "IMU 값이 안 들어옴", "보드 드라이버와 IMU 필터를 확인하세요."]);
  else {
    const t = Math.max(Math.abs(S.imu.roll), Math.abs(S.imu.pitch));
    if (t >= TILT.warn) out.push([t >= TILT.bad ? "bad" : "warn", `기울어짐 ${t.toFixed(0)}°`, "멈추고 자세를 확인하세요."]);
  }
  if (!fresh(a.scan)) out.push(["warn", "라이다 값이 안 들어옴", "주변 장애물이 안 보입니다."]);
  const hot = S.joints.filter((j) => j.temp !== null && j.temp >= TEMP.warn);
  if (hot.length) out.push(...(() => { const hi = Math.max(...hot.map((j) => j.temp)) >= TEMP.bad; return [[hi ? "bad" : "warn", hi ? "서보 뜨거움" : "서보 따뜻함",
                            hot.map((j) => `${jointName(j.name)} ${j.temp.toFixed(0)} °C`).join(", ") + " · 잠시 쉬게 하세요."]]; })());
  if (S.ctl && S.ctl.armed === false) out.push(["info", "시험 모드", "명령이 서보로 나가지 않습니다(legs_armed:=false)."]);
  if (S.ctl && S.ctl.mode === "limp") out.push(["warn", "토크 해제됨", "다시 세우려면 로봇을 받친 채 기본자세."]);
  if (S.camera_age === null) out.push(["info", "카메라 영상 없음", "팔 카메라 드라이버가 꺼져 있습니다."]);
  return out;
}

// ================================================================== render
function render() {
  const a = S.age || {};
  // status capsule
  const lag = rtt > LAG.bad ? "bad" : rtt > LAG.warn ? "warn" : "";
  $("link").textContent = rtt.toFixed(0); $("link-dot").className = "dot " + lag; $("c-link").className = "seg " + lag;
  const b = S.battery;
  if (b && fresh(a.battery)) {
    const pct = b.pct ?? Math.round(100 * Math.max(0, Math.min(1, (b.v - BATT.empty) / (BATT.full - BATT.empty))));
    const c = b.v < BATT.bad ? "bad" : b.v < BATT.warn ? "warn" : "ok";
    $("bat").className = "bat c-" + c; $("bat-i").style.width = pct + "%";
    $("batt").textContent = pct + "%"; $("batt").className = "c-" + c;
    $("batt-s").textContent = `${b.v.toFixed(1)} V` + (c !== "ok" ? " · 충전 필요" : "");
    $("c-batt").className = "seg " + (c === "ok" ? "" : c);
  } else { $("batt").textContent = "—"; $("batt-s").textContent = "값 없음"; $("bat-i").style.width = "0"; $("c-batt").className = "seg warn"; }
  renderSeam();
  const c = S.ctl || { mode: "unknown", can: {} };
  $("pose").textContent = MODE[c.mode] || c.mode;
  $("pose-s").textContent = isWalking() ? `· ${S.source === "teleop" ? "사람 조종" : S.source === "nav" ? "자율 주행" : "명령 대기"}` : "· 보행 꺼짐";
  $("c-pose").className = "seg " + (S.estop ? "bad" : c.mode === "limp" ? "warn" : "");
  // emergency stop
  document.body.classList.toggle("estop", !!S.estop);
  $("estop").classList.toggle("on", !!S.estop);
  $("estop").innerHTML = S.estop ? "<b>해제</b><small>STOP 중</small>" : "<b>STOP</b><small>Esc</small>";
  $("stopped").hidden = !S.estop;
  // badges
  const al = alertsFrom(), nBad = al.filter((x) => x[0] === "bad").length, nWarn = al.filter((x) => x[0] === "warn").length;
  $("n-alerts").hidden = !(nBad + nWarn); $("n-alerts").textContent = nBad + nWarn; $("n-alerts").className = nBad ? "" : "warn";
  // centre HUD
  const d = S.depth, dok = d && fresh(S.depth_age);
  $("dist").hidden = !(main !== "lidar" && dok && d.centre_m !== null);
  if (!$("dist").hidden) $("dist").textContent = m(d.centre_m);
  if (S.imu && fresh(a.imu)) {
    const roll = S.imu.roll, pitch = Math.max(-12, Math.min(12, S.imu.pitch));
    $("att-g").setAttribute("transform", `translate(0 ${(pitch * 2).toFixed(1)}) rotate(${(-roll).toFixed(1)})`);
    $("att-t").textContent = Math.abs(roll) >= 1 ? `${Math.abs(roll).toFixed(0)}°` : "";
    $("att").style.opacity = main === "cam" ? 1 : 0;
  } else $("att").style.opacity = main === "cam" ? 0.25 : 0;
  $("ret").hidden = main === "lidar";
  if (S.depth_range) { $("sc-near").textContent = `${S.depth_range[0]} m`; $("sc-far").textContent = `${S.depth_range[1]} m`; }

  renderSteps();
  renderFeeds();
  renderLegs();
  if (sideShows("diag")) { showAlerts(al); renderAges(); }
  renderLog();
  $("keys").classList.toggle("live", isWalking() && !S.estop);
  $("drive-s").textContent = S.estop ? "비상 정지 중" : isWalking() ? (c.mode === "walk_stairs" ? "계단: 느리게" : "누르고 있는 동안 걷기") : "보행 켜면 활성";
  if (prevMode !== null && prevMode !== c.mode) pulse(document.querySelector(".act.here"));
  prevMode = c.mode;
}

// ================================================================== mode buttons + status line
// Plain buttons (user 12/09: "단계별 파이프라인이 아니라 그냥 누르면 되게"): the current mode is marked, buttons that
// cannot act now are locked and say why; nothing is singled out as "next".
const CHECK = icon("check"), LOCK = icon("lock");
const MODE_ICON = { stand: "hexapod", walk_flat: "footprints", walk_stairs: "stairs-arrow-up-right", walk_gait: "activity", torque_off: "power" };
function renderSteps() {
  const c = S.ctl; if (!c) return;
  const here = { stand: "stand", standing: "stand", settling: "stand", walk_flat: "walk_flat", walk_stairs: "walk_stairs", walk_gait: "walk_gait", limp: "torque_off" }[c.mode];
  document.querySelectorAll(".act[data-do]").forEach((btn) => {
    const d = btn.dataset.do, why = c.can[d];
    const isHere = d === here, locked = !isHere && why !== null && why !== undefined;
    btn.disabled = isHere || locked;
    btn.className = "act" + (d === "torque_off" ? " torque" : "") + (isHere ? " here" : locked ? " lock" : "");
    btn.title = locked ? why : "";
    btn.setAttribute("aria-pressed", isHere ? "true" : "false");
    setHTML(btn.querySelector(".b"), locked ? LOCK : icon(MODE_ICON[d]));
    let sm;
    if (isHere && (c.mode === "standing" || c.mode === "settling")) sm = c.mode === "standing" ? "일어서는 중…" : "멈추는 중…";
    else if (isHere) sm = CHECK + ({ stand: "지금 서 있음", walk_flat: "지금 보행 중", walk_stairs: "지금 보행 중", walk_gait: "지금 보행 중", torque_off: "지금 힘 빠짐" }[d]);
    else if (locked) sm = esc(SHORT_WHY[why] || why);
    else sm = { stand: isWalking() ? "멈추고 서기" : `약 ${c.stand_s}초 동안 일어서기`, walk_flat: "보통 속도", walk_stairs: "느리게", walk_gait: "평지, 덜 흔들림",
                torque_off: "손으로 받친 뒤" }[d];
    setHTML(btn.querySelector("small"), sm);
  });
  let h;
  if (S.estop) h = `<b class="bad">비상 정지 중</b><span class="mut">— STOP을 눌러 해제한 뒤 기본자세부터</span>`;
  else if (c.mode === "standing") h = `<i class="pulse"></i><b>일어서는 중</b><span class="mut">— 지금 자세에서 천천히, 약 ${c.stand_s}초</span>`;
  else if (c.mode === "settling") h = `<i class="pulse"></i><b>멈추는 중</b><span class="mut">— 걸음을 멈추고 기본자세로</span>`;
  else if (isWalking()) h = `<b class="go">${MODE[c.mode]}</b><span class="mut">— W A S D Q E 를 누르고 있는 동안 걷습니다 · Space 멈춤</span>`;
  else if (c.mode === "stand") h = `<b>기본자세</b><span class="mut">— 보행 버튼(평지, 새 보행, 계단)을 누르면 걸을 수 있습니다</span>`;
  else if (c.mode === "limp") h = `<b class="warn">힘 빠짐</b><span class="mut">— 로봇을 받친 채 기본자세를 누르세요</span>`;
  else h = `<b>자세 모름</b><span class="mut">— 로봇을 받친 채 기본자세를 누르세요</span>`;
  setHTML($("hint"), h);
  renderWeld();
}

// 12/21 (user: "용접 시작 버튼하나 넣어줘 보행 옆에"): POST /weld runs choi's weld_run.py on the Jetson host
// (tools/jetson/weld_listener.py); /state weld {running, rc, started, log} (null: no listener). E-stop stops it.
let weldWas = null, weldMsg = null, weldMsgT = 0;
function renderWeld() {
  const b = $("weld-btn"), w = S.weld, c = S.ctl || {};
  if (!b) return;
  const run = !!(w && w.running);
  if (weldWas === true && w && !run) { weldMsg = w.rc === 0 ? "완료" : `실패(${w.rc})`; weldMsgT = Date.now(); }
  if (w) weldWas = run;
  const flash = weldMsg && Date.now() - weldMsgT < 8000;
  const why = S.estop ? "비상 정지 중" : isWalking() ? "보행 중: 기본자세 먼저" : null;
  b.disabled = run || !!why;
  b.className = "act" + (run ? " here" : why ? " lock" : "");
  b.title = w && w.log ? `로그: ${w.log}` : (why || "");
  setHTML(b.querySelector(".b"), why && !run ? LOCK : icon("zap"));
  setHTML(b.querySelector(".l"), run ? "용접 중…" : flash ? `용접 ${weldMsg}` : "용접 시작");
  setHTML(b.querySelector("small"), run ? "비상 정지(STOP)로 멈춤" : why ? esc(why) : !w ? "실행기 꺼짐" : "레이저 · 기본자세에서");
}
$("weld-btn").onclick = async () => {
  if (!await ask({ title: "용접을 시작할까요?", body: "레이저가 켜집니다. 로봇이 기본자세이고 용접판 앞에 있나요?",
                   ok: "용접 시작", level: "warn", iconName: "zap" })) return;
  try {
    const r = await fetch("/weld", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    const j = await r.json();
    if (!j.ok) toast(`용접 안 됨: ${j.why}`, "warn", 7000);
    else { S.weld = j.weld; renderWeld(); }
  } catch (e) { toast("로봇에 보내지 못했습니다. 연결을 확인하세요.", "bad", 6000); }
};
function setHTML(el, html) { if (el.dataset.h !== html) { el.innerHTML = html; el.dataset.h = html; } }

async function doMode(d) {
  if (d === "torque_off" && !await ask({ title: "토크를 해제할까요?", body: "모든 서보의 힘이 빠져 로봇이 주저앉습니다.\n로봇을 손으로 받친 뒤에 누르세요.",
                                         ok: "토크 해제", level: "warn", iconName: "power" })) return;
  if (d.startsWith("walk") && !isWalking() && !await ask({ title: `${MODE[d]}을 시작할까요?`,
      body: `보행 정책이 켜집니다. 그 뒤로는 W A S D Q E를 누르고 있는 동안 걷고, 떼면 멈춥니다.${d === "walk_stairs" ? "\n계단 보행은 속도 상한이 낮습니다." : d === "walk_gait" ? "\n룰베이스 보행은 정해진 삼각 걸음새로 걷습니다(기본). 평지 전용입니다." : "\n강화학습 정책(r1i)으로 걷습니다."}`,
      ok: "보행 시작", iconName: MODE_ICON[d] })) return;
  try {
    const r = await fetch("/mode", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ do: d }) });
    const j = await r.json();
    if (!j.ok) toast(`안 됨: ${j.why}`, "warn", 5000);
  } catch (e) { toast("로봇에 보내지 못했습니다. 연결을 확인하세요.", "bad", 6000); }
}
document.querySelectorAll(".act[data-do]").forEach((b) => b.onclick = () => doMode(b.dataset.do));

// ================================================================== sidebar: tabs, fold, pill
function placePill() {
  const t = document.querySelector('.tab[aria-selected="true"]'), p = document.querySelector(".pill");
  if (!t || narrow()) return;
  p.style.transform = `translateY(${t.offsetTop}px)`; p.style.height = t.offsetHeight + "px";
}
function setTab(t, start) {
  const changed = t !== tab;
  tab = t; store.set("rsp.tab", t);
  if (!start && folded && !narrow()) setFold(false);
  document.querySelectorAll(".tab").forEach((x) => x.setAttribute("aria-selected", x.dataset.tab === t ? "true" : "false"));
  document.querySelectorAll(".pg").forEach((p) => { p.hidden = p.dataset.pg !== t; if (!p.hidden && changed && !start) enter(p); });
  placePill();
  if (S) { if (t === "log") logKey = ""; render(); }
}
function setFold(f) {
  folded = f; store.set("rsp.fold", f ? "1" : "0");
  document.body.classList.toggle("fold", f);
  $("fold-t").textContent = f ? "펴기" : "접기";
  $("fold").querySelector("use").setAttribute("href", `assets/icons.svg#${f ? "panel-right-open" : "panel-right-close"}`);
  if (S) render();
}
document.querySelectorAll(".tab").forEach((b) => b.onclick = () => {
  if (b.dataset.tab === tab && !folded && !narrow()) setFold(true); else setTab(b.dataset.tab);
});
$("fold").onclick = () => setFold(!folded);
$("stage").addEventListener("transitionend", (e) => { if (e.target === $("stage") && S) render(); });

function showAlerts(list) {
  if (!list.length) list = [["ok", "문제 없음", "모든 값이 제때 들어오고 있습니다."]];
  const IC = { bad: "octagon-x", warn: "triangle-exclamation-point", info: "info", ok: "circle-check" };
  setHTML($("alerts"), list.map(([lv, t, w]) => `<div class="al ${lv}"><span class="ic">${icon(IC[lv])}</span><div><b>${esc(t)}</b>${esc(w)}</div></div>`).join(""));
}
function renderAges() {
  const a = S.age || {};
  const rows = [["IMU", a.imu], ["서보", a.joints], ["라이다", a.scan], ["배터리", a.battery], ["팔 카메라", S.camera_age], ["깊이", S.depth_age]];
  setHTML($("ages"), rows.map(([n, v]) => {
    const cls = v === null || v === undefined ? "off" : v > STALE ? "stale" : "";
    const txt = cls === "off" ? "없음" : v < 1 ? `${Math.round(v * 1000)} ms 전` : `${v.toFixed(1)} 초 전`;
    return `<div class="age ${cls}"><i class="dot ${cls === "stale" ? "warn" : cls === "off" ? "bad" : ""}"></i><span class="nm">${n}</span><span class="v">${txt}</span></div>`;
  }).join(""));
}

// log: filter chips, new lines highlighted and (after the first load) shown as toasts
let logKey = "", logFilter = "all", logSeen = null;
const logLevel = (msg) => /EMERGENCY|비상|오류|error|fail|실패|끊/i.test(msg) ? "bad"
  : /토크 해제|경고|warn|낮음|부족|뜨거/i.test(msg) ? "warn" : /기본자세|보행|walking|stand|걸음|멈춤/i.test(msg) ? "mode" : "";
function renderLog() {
  const lines = S.log || [];
  const key = lines.length + (lines.length ? lines[lines.length - 1].join() : "");
  // toasts for lines that arrived since the last look (not on the first load)
  const sig = lines.map((l) => l.join("|"));
  if (logSeen === null) logSeen = new Set(sig);
  else for (const [t, msg] of lines) {
    const k = t + "|" + msg;
    if (logSeen.has(k)) continue;
    logSeen.add(k);
    if (/^walking policy|^dashboard on/.test(msg)) continue;
    const lv = logLevel(msg);
    toast(msg, lv === "mode" ? (/도착/.test(msg) ? "ok" : "info") : lv || "info");
  }
  if (!sideShows("log") || key + logFilter === logKey) return;
  const fresh = logKey !== "" && logKey.endsWith(logFilter);
  const prevLen = fresh ? $("log").children.length : null;
  logKey = key + logFilter;
  const show = lines.filter(([, msg]) => logFilter === "all" || (logFilter === "warn" ? ["bad", "warn"].includes(logLevel(msg)) : logLevel(msg) === "mode"));
  const box = $("log");
  if (!show.length) { box.innerHTML = `<div class="log-empty">해당하는 기록이 없습니다</div>`; return; }
  box.replaceChildren(...show.map(([t, msg], i) => {
    const r = document.createElement("div");
    r.className = `lg ${logLevel(msg)}` + (prevLen !== null && i >= prevLen ? " new" : "");
    r.innerHTML = `<span class="t">${esc(t)}</span><span class="m">${esc(msg)}</span>`;
    return r;
  }));
  box.scrollTop = box.scrollHeight;
}
document.querySelectorAll(".filters .chip").forEach((c) => c.onclick = () => {
  logFilter = c.dataset.f;
  document.querySelectorAll(".filters .chip").forEach((x) => { x.classList.toggle("on", x === c); x.setAttribute("aria-checked", x === c); });
  logKey = ""; if (S) renderLog();
});

// ================================================================== feeds: the main view and the two sensor slots
const frames = { cam: null, depth: null };   // latest blob URL per picture feed
const slotFeed = (s) => SLOT[s] === main ? "cam" : SLOT[s];
const slotEl = (s) => document.querySelector(`.feed[data-slot="${s}"]`);
const stageEl = () => main === "lidar" ? $("bigscan") : $("pic");
function setMain(f) {
  if (f === main) return;
  const from = main;
  const src = ["a", "b"].find((s) => slotFeed(s) === f);
  morph(() => { main = f; if (S) render(); else renderFeeds(); },
        () => { if (src) slotEl(src).querySelector(".fb").style.viewTransitionName = "vt-in"; stageEl().style.viewTransitionName = "vt-out"; },
        () => { document.querySelectorAll("#pic, #bigscan, .fb").forEach((e) => e.style.viewTransitionName = "");
                stageEl().style.viewTransitionName = "vt-in";
                const dst = ["a", "b"].find((s) => slotFeed(s) === from);
                if (dst) slotEl(dst).querySelector(".fb").style.viewTransitionName = "vt-out"; });
}
function renderFeeds() {
  const lid = main === "lidar";
  $("bigscan").hidden = !lid;
  if (lid && S) drawScan($("bigscan"), 3.0, true);
  const pic = $("pic"); pic.hidden = lid; pic.dataset.feed = main;
  if (!lid && frames[main] && pic.src !== frames[main]) pic.src = frames[main];
  const fill = $("fill"), ff = lid ? "cam" : main;
  fill.dataset.feed = ff; if (frames[ff] && fill.src !== frames[ff]) fill.src = frames[ff];
  $("nocam").hidden = !S || S.camera_age !== null || main !== "cam";
  $("mainchip").hidden = main === "cam"; $("main-name").textContent = FEED[main];
  for (const s of ["a", "b"]) {
    const el = slotEl(s), f = slotFeed(s), own = SLOT[s];
    const img = el.querySelector("img"), cv = el.querySelector("canvas"), none = el.querySelector(".none");
    el.querySelector(".ft").textContent = FEED[f];
    setHTML(el.querySelector(".swap"), f === "cam" ? `${icon("undo-2")}${FEED[own]} 되돌리기` : `${icon("maximize-2")}크게 보기`);
    el.querySelector(".fb").setAttribute("aria-label", f === "cam" ? `${FEED[own]}을(를) 사이드바로 되돌리기` : `${FEED[f]}을(를) 메인 화면에 크게 보기`);
    const sc = el.querySelector(".scale"); if (sc) sc.hidden = f !== "depth";
    let meta = "";
    if (f === "lidar") {
      img.hidden = true; cv.hidden = false; none.hidden = true;
      if (S && sideShows("sense")) drawScan(cv, 2.0, false);
      const n = S && nearest();
      meta = S && S.scan && fresh(S.age.scan) ? `위 = 앞 · 원 0.5 m${n ? ` · 가장 가까움 ${m(n[1])}` : ""}` : "값 없음";
    } else {
      cv.hidden = true; img.hidden = false; img.dataset.feed = f;
      if (frames[f] && img.src !== frames[f]) img.src = frames[f];
      const missing = S && (f === "cam" ? S.camera_age === null : S.depth_age === null);
      none.hidden = !missing; none.querySelector("span").textContent = `${FEED[f]} 영상 없음`;
      const d = S && S.depth;
      if (f === "depth") meta = d && fresh(S.depth_age) ? `유효 ${Math.round(d.valid_pct)}% · 가장 가까움 ${m(d.nearest_m)}` : "";
      if (f === "cam") meta = "메인 화면과 자리를 바꿨습니다";
    }
    el.querySelector(".meta").textContent = meta;
  }
}
for (const s of ["a", "b"]) {
  const el = slotEl(s), fb = el.querySelector(".fb");
  const go = () => setMain(slotFeed(s) === "cam" ? "cam" : SLOT[s]);
  fb.addEventListener("click", go);
  fb.addEventListener("keydown", (e) => { if (e.key === " ") { e.preventDefault(); e.stopPropagation(); go(); } });
}
$("main-back").onclick = () => setMain("cam");

function imgLoop(path, feed, want) {
  async function step() {
    const t0 = performance.now();
    if (want()) {
      try {
        const r = await fetch(path, { cache: "no-store" });
        if (r.status === 200) {
          const url = URL.createObjectURL(await r.blob()), old = frames[feed];
          frames[feed] = url;
          document.querySelectorAll(`img[data-feed="${feed}"]`).forEach((el) => { if (!el.hidden) el.src = url; });
          if (old) setTimeout(() => URL.revokeObjectURL(old), 1500);
        }
      } catch (e) {}
    }
    setTimeout(step, Math.max(0, 100 - (performance.now() - t0)));
  }
  step();
}

// ================================================================== lidar: rings, fading trail of the last scans
const trail = [];
function nearest() {
  const sc = S && S.scan; let near = null;
  if (sc) for (const [ang, r] of sc.pts) if (r > SELF_R && (!near || r < near[1])) near = [ang, r];
  return near;
}
function fit(c) {
  const r = window.devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight;
  if (c.width !== Math.round(w * r) || c.height !== Math.round(h * r)) { c.width = Math.round(w * r); c.height = Math.round(h * r); }
  const g = c.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, w, h); return [g, w, h];
}
function drawScan(cv, range, big) {
  const [g, W, H] = fit(cv);
  if (!W || !H) return;
  const cx = W / 2, cy = H * (big ? 0.55 : 0.58), px = Math.min(W / 2, cy, H - cy) * 0.94 / range;
  const fs = parseFloat(getComputedStyle(document.documentElement).fontSize);
  // rings + cross hairs
  for (let r = 0.5; r <= range + 1e-6; r += 0.5) {
    g.strokeStyle = r % 1 === 0 ? "rgba(255,255,255,.16)" : "rgba(255,255,255,.07)"; g.lineWidth = 1;
    g.beginPath(); g.arc(cx, cy, r * px, 0, 2 * Math.PI); g.stroke();
  }
  g.strokeStyle = "rgba(255,255,255,.06)";
  g.beginPath(); g.moveTo(cx - range * px, cy); g.lineTo(cx + range * px, cy); g.moveTo(cx, cy - range * px); g.lineTo(cx, cy + range * px); g.stroke();
  g.fillStyle = "rgba(198,208,220,.75)"; g.font = `600 ${Math.round(fs * (big ? 0.85 : 0.68))}px Pretendard, system-ui, sans-serif`;
  for (let r = 1; r <= range + 1e-6; r += 1) g.fillText(`${r} m`, cx + 5, cy - r * px + fs * 0.95);
  // points: this scan bright, the last few fainter
  const sc = S && S.scan, ok = sc && fresh(S.age.scan);
  const dot = big ? 2.4 : 1.7;
  const draw = (pts, col) => {
    g.fillStyle = col;
    for (const [ang, r] of pts) {
      if (!(r > SELF_R)) continue;
      const x = cx - r * Math.sin(ang) * px, y = cy - r * Math.cos(ang) * px;
      if (x < 0 || x > W || y < 0 || y > H) continue;
      g.beginPath(); g.arc(x, y, dot, 0, 2 * Math.PI); g.fill();
    }
  };
  trail.forEach((pts, i) => draw(pts, `rgba(134,239,172,${0.08 + i * 0.07})`));
  if (sc) draw(sc.pts, ok ? "#86efac" : "#66758a");
  // the robot, front up
  const k = big ? 1.7 : 1;
  g.fillStyle = "rgba(96,165,250,.14)"; g.beginPath(); g.arc(cx, cy, 26 * k, 0, 2 * Math.PI); g.fill();
  g.fillStyle = "#e2e8f0"; g.beginPath(); g.roundRect(cx - 7 * k, cy - 11 * k, 14 * k, 22 * k, 4 * k); g.fill();
  g.fillStyle = "#60a5fa"; g.beginPath(); g.moveTo(cx, cy - 21 * k); g.lineTo(cx + 5.5 * k, cy - 13.5 * k); g.lineTo(cx - 5.5 * k, cy - 13.5 * k); g.fill();
  const near = SHOW_NEAR && ok ? nearest() : null;
  if (near) {
    const [ang, r] = near, col = r < NEAR.bad ? "#ef4444" : r < NEAR.warn ? "#f59e0b" : "#94a3b8";
    g.fillStyle = col; g.beginPath(); g.arc(cx - r * Math.sin(ang) * px, cy - r * Math.cos(ang) * px, big ? 6 : 4, 0, 2 * Math.PI); g.fill();
  }
}
function pushTrail() { if (S && S.scan) { trail.push(S.scan.pts); while (trail.length > 3) trail.shift(); } }

// ================================================================== legs: map + list, hover links the two
const LEFT = { F: [[78, 62], [67, 53.4], [49.6, 39.8], [25, 31.5]], M: [[78, 95], [64, 95], [42, 95], [17.5, 103.6]],
               R: [[78, 128], [67, 136.6], [49.6, 150.2], [33.2, 170.3]] };
const PARTS = ["coxa", "femur", "tibla"], PART = { coxa: "어깨", femur: "허벅지", tibla: "종아리" };
const LEGS = ["LF", "LM", "LR", "RF", "RM", "RR"];
function jointName(n) {
  const mm = n.match(/^(coxa|femur|tibla)_(\w\w)_joint$/);
  return mm ? `${mm[2]} ${PART[mm[1]]}` : n.replace("joint", "팔 ");
}
const COL = { ok: "#4ade80", warn: "#fbbf24", bad: "#f87171", none: "#66758a" };
const lvl = (j) => !j ? null : (j.temp !== null && j.temp >= TEMP.bad) ? Math.max(0.8, j.load ?? 0)
                             : (j.temp !== null && j.temp >= TEMP.warn) ? Math.max(0.5, j.load ?? 0) : j.load;
const lvlKey = (v) => v === null || v === undefined ? "none" : v < 0.5 ? "ok" : v < 0.8 ? "warn" : "bad";
function jStatus(j) {   // [text, sort key, level]
  if (j.err) return [`오류 ${j.err}`, 1.2, "bad"];
  if (j.temp !== null && j.temp >= TEMP.bad) return ["뜨거움", 1.1, "bad"];
  if (j.temp !== null && j.temp >= TEMP.warn) return ["따뜻함", 0.79, "warn"];
  if (j.load === null || j.load === undefined) return ["값 없음", -1, "none"];
  if (j.load >= 0.8) return ["부하 높음", j.load, "bad"];
  if (j.load >= 0.5) return ["부하 보통", j.load, "warn"];
  return ["정상", j.load, "ok"];
}
let hoverJ = null, legsBuilt = false, order = [], orderT = 0;
const rowEl = {};
function buildLegs() {
  const NS = "http://www.w3.org/2000/svg", svg = $("legs");
  const mk = (tag, attrs, parent = svg) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); parent.append(e); return e; };
  mk("rect", { x: 78, y: 52, width: 34, height: 86, rx: 10, fill: "rgba(30,41,59,.85)", stroke: "rgba(255,255,255,.22)" });
  mk("path", { d: "M95 43 l6.5 8.5 h-13z", fill: "#60a5fa" });
  for (const leg of LEGS) {
    const sx = leg[0] === "L" ? -1 : 1, pts = LEFT[leg[1]].map(([x, y]) => [sx < 0 ? x : 190 - x, y]);
    PARTS.forEach((p, i) => {
      const g = mk("g", { class: "jg", "data-j": `${p}_${leg}_joint` });
      mk("line", { class: "seg-l", x1: pts[i][0], y1: pts[i][1], x2: pts[i + 1][0], y2: pts[i + 1][1] }, g);
    });
    PARTS.forEach((p, i) => {
      const g = svg.querySelector(`g[data-j="${p}_${leg}_joint"]`);
      mk("circle", { class: "jt", cx: pts[i][0], cy: pts[i][1], r: 4 }, g);
    });
    mk("text", { class: "lt", "data-leg": leg, x: pts[3][0] + sx * 7, y: pts[3][1] + 4, "text-anchor": sx < 0 ? "end" : "start" }).textContent = leg;
  }
  svg.addEventListener("pointerover", (e) => { const g = e.target.closest(".jg"); setHover(g ? g.dataset.j : null); });
  svg.addEventListener("pointerleave", () => setHover(null));
  $("jrows").addEventListener("pointerover", (e) => { const r = e.target.closest(".jr"); setHover(r ? r.dataset.j : null); });
  $("jrows").addEventListener("pointerleave", () => setHover(null));
  legsBuilt = true;
}
function setHover(j) {
  if (j === hoverJ) return; hoverJ = j;
  document.querySelectorAll("#legs .jg").forEach((g) => g.classList.toggle("hl", g.dataset.j === j));
  Object.values(rowEl).forEach((r) => r.classList.toggle("hl", r.dataset.j === j));
}
function renderLegs() {
  const J = Object.fromEntries(S.joints.map((j) => [j.name, j]));
  let okN = 0, known = 0, bad = 0, worst = null;
  for (const j of S.joints) {
    if (j.name.startsWith("joint")) continue;
    const v = lvl(j);
    if (v !== null && v !== undefined) { known++; if (v < 0.8) okN++; else bad++; }
    const st = jStatus(j); if (st[2] !== "ok" && st[2] !== "none" && (!worst || st[1] > worst[1][1])) worst = [j, st];
  }
  $("n-legs").hidden = !bad; $("n-legs").textContent = bad;
  if (!sideShows("legs")) return;
  if (!legsBuilt) buildLegs();
  for (const g of $("legs").querySelectorAll(".jg")) {
    const col = COL[lvlKey(lvl(J[g.dataset.j]))];
    g.firstChild.setAttribute("stroke", col); g.lastChild.setAttribute("stroke", col);
  }
  for (const t of $("legs").querySelectorAll(".lt")) {
    const hurt = PARTS.some((p) => (lvl(J[`${p}_${t.dataset.leg}_joint`]) ?? 0) >= 0.8);
    t.setAttribute("fill", hurt ? "#fca5a5" : "#95a3b5");
  }
  $("j-ok").textContent = known ? `${okN} / ${known}` : "읽기 꺼짐";
  document.querySelectorAll("#armdots i").forEach((e, i) => { e.style.background = COL[lvlKey(lvl(J[`joint${i + 1}`]))]; });
  const jw = $("jworst");
  if (worst) setHTML(jw, `<span class="k">먼저 볼 것</span><b style="color:${COL[worst[1][2]]}">${esc(jointName(worst[0].name))}</b>${worst[1][0]}`);
  else setHTML(jw, `<span class="k">먼저 볼 것</span>${known ? "없음 · 모두 정상" : "서보 읽기가 꺼져 있습니다"}`);
  // list rows, updated in place; re-ordered (worst first) at most once a second, with a FLIP slide
  for (const j of S.joints) {
    let r = rowEl[j.name];
    if (!r) {
      r = document.createElement("div"); r.className = "jr"; r.dataset.j = j.name;
      r.innerHTML = `<span class="nm"><span class="n"></span><small></small></span><span class="meter"><i></i></span><span class="pc"></span><span class="tc"></span>`;
      rowEl[j.name] = r; $("jrows").append(r);
    }
    const [txt, , lv] = jStatus(j);
    r.querySelector(".n").textContent = jointName(j.name);
    const sm = r.querySelector("small"); sm.textContent = lv === "ok" ? "" : txt; sm.style.color = COL[lv]; sm.hidden = lv === "ok";
    const bar = r.querySelector(".meter i");
    bar.style.width = j.load === null ? "0" : `${Math.round(j.load * 100)}%`; bar.style.background = COL[lvlKey(j.load)];
    r.querySelector(".pc").textContent = j.load === null ? "—" : `${Math.round(j.load * 100)}%`;
    const tc = r.querySelector(".tc"); tc.textContent = j.temp === null ? "—" : `${j.temp.toFixed(0)} °C`;
    tc.style.color = j.temp !== null && j.temp >= TEMP.warn ? COL[j.temp >= TEMP.bad ? "bad" : "warn"] : "";
  }
  const now = performance.now();
  if (now - orderT > 1000) {
    orderT = now;
    const next = S.joints.map((j) => [j.name, jStatus(j)[1]]).sort((x, y) => y[1] - x[1]).map((x) => x[0]);
    if (next.join() !== order.join()) {
      const before = Object.fromEntries(Object.entries(rowEl).map(([k, r]) => [k, r.offsetTop]));
      order = next; order.forEach((n) => $("jrows").append(rowEl[n]));
      if (!reduced()) for (const n of order) {
        const dy = before[n] - rowEl[n].offsetTop;
        if (dy) rowEl[n].animate([{ transform: `translateY(${dy}px)` }, { transform: "none" }], { duration: 320, easing: "cubic-bezier(.16,1,.3,1)" });
      }
    }
  }
}

// ================================================================== driving: hold to move, release = stop
const held = new Set(), MOVE = new Set("wasdqe");
let wasMoving = false;
function command() {
  const k = LEVELS[speed], [lo, hi, ly, lw] = limits;
  let vx = 0, vy = 0, wz = 0;
  if (held.has("w")) vx += hi * k; if (held.has("s")) vx += lo * k;
  if (held.has("q")) vy += ly * k; if (held.has("e")) vy -= ly * k;
  if (held.has("a")) wz += lw * k; if (held.has("d")) wz -= lw * k;
  return { vx, vy, wz };
}
function showVel(v) {
  $("vel").innerHTML = (v.vx || v.vy || v.wz)
    ? `<b><span>앞</span>${v.vx.toFixed(2)}</b><b><span>옆</span>${v.vy.toFixed(2)} m/s</b><b><span>회전</span>${(v.wz * 180 / Math.PI).toFixed(0)}°/s</b>` : "";
}
async function send(v) {
  showVel(v);
  try {
    const r = await fetch("/cmd", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(v) });
    if (r.status === 409) showVel({ vx: 0, vy: 0, wz: 0 });
  } catch (e) {}
}
setInterval(() => {
  if (held.size) { send(command()); wasMoving = true; }
  else if (wasMoving) { send({ vx: 0, vy: 0, wz: 0 }); wasMoving = false; }
}, 100);
function press(k) {
  if (k === " ") { held.clear(); send({ vx: 0, vy: 0, wz: 0 }); wasMoving = false; }
  else if (MOVE.has(k)) {
    held.add(k); send(command());
    // walking is off: point at the walk buttons
    if (S && !isWalking()) document.querySelectorAll('.act[data-do^="walk"]:not(:disabled)').forEach((b) => { b.classList.remove("flash"); void b.offsetWidth; b.classList.add("flash"); });
  }
  showKeys();
}
function release(k) { held.delete(k); showKeys(); if (!held.size && wasMoving) { send({ vx: 0, vy: 0, wz: 0 }); wasMoving = false; } }
function releaseAll() { if (held.size || wasMoving) { held.clear(); send({ vx: 0, vy: 0, wz: 0 }); wasMoving = false; } showKeys(); }
function showKeys() { document.querySelectorAll(".kc").forEach((e) => e.classList.toggle("down", held.has(e.dataset.k))); }
function setSpeed(s) {
  speed = s;
  document.querySelectorAll("#speed button").forEach((b) => b.setAttribute("aria-checked", +b.dataset.s === s ? "true" : "false"));
  document.querySelector("#speed .thumb").style.transform = `translateX(${(s - 1) * 100}%)`;
}
window.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === "escape") { estop(true); return; }                     // always, dialogs included (they close too)
  if (dialogOpen()) { if (MOVE.has(k)) e.preventDefault(); return; }  // Enter etc. belong to the dialog
  if (k === "`") { e.preventDefault(); if (!e.repeat && !narrow()) setFold(!folded); return; }
  if (k === "f" && !e.repeat) { fullscreen(); return; }
  if (k === "p" && !e.repeat) { snapshot(); return; }
  if (k === "?") { $("help").showModal(); return; }
  if (["1", "2", "3"].includes(k)) { setSpeed(+k); return; }
  if (k === " " || MOVE.has(k)) { e.preventDefault(); if (!e.repeat) press(k); }
});
window.addEventListener("keyup", (e) => { const k = e.key.toLowerCase(); if (MOVE.has(k)) release(k); });
window.addEventListener("blur", releaseAll);
document.addEventListener("visibilitychange", () => { if (document.hidden) releaseAll(); });
document.querySelectorAll(".kc").forEach((el) => {
  el.addEventListener("pointerdown", (e) => { e.preventDefault(); el.setPointerCapture(e.pointerId); press(el.dataset.k); });
  const up = () => release(el.dataset.k);
  el.addEventListener("pointerup", up); el.addEventListener("pointercancel", up);
});
document.querySelectorAll("#speed button").forEach((b) => b.onclick = () => setSpeed(+b.dataset.s));

// ================================================================== emergency stop
async function estop(on) {
  if (on) releaseAll();
  try { await fetch("/estop", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ on }) }); }
  catch (e) { toast("비상 정지를 보내지 못했습니다. 로봇 전원 스위치를 쓰세요.", "bad", 12000); }
}
$("estop").onclick = async () => {
  if (S && S.estop) {
    if (await ask({ title: "비상 정지를 해제할까요?", body: "해제하면 다시 조종 명령이 나갑니다.\n로봇 주변에 사람이 없는지 확인하세요.",
                    ok: "해제", level: "bad", iconName: "octagon-x" })) estop(false);
  } else estop(true);
};

// ================================================================== seam detection (12/20)
// S.seam is the TensorRT seam viewer's state (null: not running). While it is on, /camera.jpg is the drawn picture.
// The weld program turns it on by itself; the button is the manual switch (it cannot turn the weld's off).
let seamWas = null;
function renderSeam() {
  const b = $("t-seam"), z = S.seam;
  b.hidden = false;
  b.disabled = !z;
  b.setAttribute("aria-pressed", z && z.on ? "true" : "false");
  b.title = !z ? "용접선 검출기 꺼짐 (Jetson에서 seam_view.sh host)"
    : z.weld ? "용접 중: 용접선 검출 자동으로 켜짐"
    : z.manual ? `용접선 검출 켜짐${z.ms != null ? ` · ${z.ms} ms` : ""} · 누르면 끄기` : "용접선 검출 켜기";
  const now = z ? (z.weld ? "weld" : z.on ? "manual" : "off") : null;
  if (seamWas !== null && now === "weld" && seamWas !== "weld") toast("용접 시작: 용접선 검출 켜짐", "info");
  if (seamWas === "weld" && now === "off") toast("용접 끝: 용접선 검출 꺼짐", "info");
  seamWas = now;
}
$("t-seam").onclick = async () => {
  if (!S || !S.seam) return;
  const on = !S.seam.manual;
  if (!on && S.seam.weld) { toast("용접 중에는 용접 프로그램이 검출을 켜 둡니다", "warn"); return; }
  try {
    const r = await fetch("/seam", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ on }) });
    const j = await r.json();
    if (!j.ok) { toast(`안 됨: ${j.why}`, "warn", 5000); return; }
    S.seam = j.seam; renderSeam();
    toast(on ? "용접선 검출 켜짐: 팔 카메라 화면에 표시" : "용접선 검출 꺼짐", on ? "ok" : "info");
    if (on && main !== "cam") setMain("cam");
  } catch (e) { toast("로봇에 보내지 못했습니다. 연결을 확인하세요.", "bad", 6000); }
};

// ================================================================== tools: fullscreen, snapshot, help
function fullscreen() {
  if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen?.().catch(() => {});
}
document.addEventListener("fullscreenchange", () =>
  $("t-full").querySelector("use").setAttribute("href", `assets/icons.svg#${document.fullscreenElement ? "minimize" : "fullscreen"}`));
function snapshot() {
  const ts = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
  const save = (url, ext) => { const a = document.createElement("a"); a.href = url; a.download = `rospider_${FEED[main]}_${ts}.${ext}`; a.click(); };
  if (main === "lidar") $("bigscan").toBlob((b) => { const u = URL.createObjectURL(b); save(u, "png"); setTimeout(() => URL.revokeObjectURL(u), 2000); });
  else if (frames[main]) save(frames[main], "jpg");
  else { toast("저장할 영상이 아직 없습니다", "warn"); return; }
  toast(`${FEED[main]} 화면을 저장했습니다`, "ok");
}
$("t-full").onclick = fullscreen;
$("t-shot").onclick = snapshot;
$("t-help").onclick = () => $("help").showModal();
$("help").addEventListener("click", (e) => { if (e.target === $("help")) $("help").close(); });

document.addEventListener("pointerup", (e) => {
  if (e.pointerType !== "mouse" && e.pointerType !== "pen") return;
  const a = document.activeElement; if (a && a !== document.body && !a.closest("dialog")) a.blur();
});

// ================================================================== start
setFold(folded); setTab(tab, true); setSpeed(2);
document.fonts?.ready.then(placePill);
window.addEventListener("resize", () => { placePill(); if (S) render(); });
setInterval(pushTrail, 400);
poll();
imgLoop("/camera.jpg", "cam", () => true);
imgLoop("/depth.jpg", "depth", () => main === "depth" || sideShows("sense"));
