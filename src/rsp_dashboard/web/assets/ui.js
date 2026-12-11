// Small UI parts for the demo view: icons, toasts, the confirm dialog, and motion helpers.
export const $ = (id) => document.getElementById(id);
export const reduced = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const SPRITE = "assets/icons.svg";
export const icon = (name, cls = "i") => `<svg class="${cls}"><use href="${SPRITE}#${name}"/></svg>`;

// ------------------------------------------------------------------ toasts (top right of the stage, 3.5 s)
const LEVEL_ICON = { ok: "circle-check", warn: "triangle-exclamation-point", bad: "octagon-x", info: "info" };
export function toast(text, level = "info", ms = 3500) {
  const box = $("toasts");
  const el = document.createElement("div");
  el.className = `toast ${level}`;
  el.innerHTML = icon(LEVEL_ICON[level] || "info");
  const t = document.createElement("span"); t.textContent = text;
  const tm = document.createElement("span"); tm.className = "tm"; tm.textContent = new Date().toTimeString().slice(0, 8);
  el.append(t, tm);
  box.prepend(el);
  while (box.children.length > 4) box.lastElementChild.remove();
  if (!reduced()) el.animate([{ opacity: 0, transform: "translateX(16px) scale(.98)" }, { opacity: 1, transform: "none" }],
                             { duration: 260, easing: "cubic-bezier(.16,1,.3,1)" });
  setTimeout(() => {
    const done = () => el.remove();
    if (reduced()) return done();
    el.animate([{ opacity: 1 }, { opacity: 0, transform: "translateX(12px)" }], { duration: 200, easing: "ease-in" }).onfinish = done;
  }, ms);
}

// ------------------------------------------------------------------ confirm dialog: resolves true / false
// level: info | warn | bad (icon colour and the confirm button); Enter confirms, the 취소 button or a backdrop click cancels.
// Esc is also the emergency stop: app.js still gets the key, so Esc both cancels this and stops the robot.
export function ask({ title, body, ok = "확인", level = "info", iconName = "info" }) {
  const d = $("dlg");
  $("dlg-t").textContent = title;
  $("dlg-b").textContent = body;
  $("dlg-i").className = "di " + (level === "info" ? "" : level);
  $("dlg-i").innerHTML = icon(iconName);
  const okb = $("dlg-ok");
  okb.className = "btn " + (level === "bad" || level === "warn" ? "danger" : "primary");
  okb.innerHTML = `${ok} <kbd>Enter</kbd>`;
  return new Promise((resolve) => {
    d.returnValue = "";
    const close = () => { d.removeEventListener("close", close); d.removeEventListener("click", outside); resolve(d.returnValue === "ok"); };
    const outside = (e) => { if (e.target === d) d.close("no"); };
    d.addEventListener("close", close);
    d.addEventListener("click", outside);
    d.showModal();
    okb.focus();
  });
}
export const dialogOpen = () => $("dlg").open || $("help").open;

// ------------------------------------------------------------------ motion
export function pulse(el) {
  if (!el || reduced()) return;
  el.animate([{ transform: "scale(1)" }, { transform: "scale(1.045)" }, { transform: "scale(1)" }], { duration: 420, easing: "cubic-bezier(.16,1,.3,1)" });
}
export function enter(el) {
  if (!el || reduced()) return;
  el.animate([{ opacity: 0, transform: "translateY(10px)" }, { opacity: 1, transform: "none" }], { duration: 260, easing: "cubic-bezier(.16,1,.3,1)" });
}
// run `update` inside a view transition when the browser has one (Chrome 111+, Firefox 144+, Safari 18+)
export function morph(update, before, after) {
  if (!document.startViewTransition || reduced()) { update(); return; }
  before && before();
  const vt = document.startViewTransition(() => { update(); after && after(); });
  vt.finished.finally(() => document.querySelectorAll("[style*='view-transition-name']").forEach((e) => e.style.viewTransitionName = ""));
}
