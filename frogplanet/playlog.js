// FROG PLANET PLAY RECORD (Iris, Dec 20 2026), built on Beeline's playlog.js (~/projects/paper_plane/web/playlog.js, itself built on Native
// Flora's) and the same endpoint (pottery/site_serve.py POST /probably/playlog). Online kits (GameAnalytics, Plausible, self-hosted Umami)
// count page views or need accounts; ours tells a play in words and keeps nothing about who.
// Ivy, Dec 9 2026: "Record everything they do and have an opt out toggle that you can untick that says help the dev make the game better".
// It WATCHES the game's state through window.__G() four times a second and edits nothing in the game.
// Rows: [t, 'planet', n, name]  a planet began (or was retried)      [t, 'won', n, seconds, hops]  its three stars collected
//       [t, 'dead', n, cause, seconds, hops]  cause = guard / hunter / kamikaze / snake / water / blast
//       [t, 'credits']  the credits page opened                       [t, 'hide'] / [t, 'show']  tab hidden or back
// NOTHING ABOUT WHO: no address, no name, no browser string is sent, and the server writes nothing about the sender.
// Untick the box: nothing is recorded and anything waiting is thrown away. Nothing is sent before the first hop.
(function () {
  const URL_ = "https://pot.locomot.io/probably/playlog", KEY = "frogHelpDev";
  let on = true; try { on = localStorage[KEY] !== "0"; } catch (e) {}
  // "ours": opened once with ?maker, or a browser that already had progress when this recorder first loaded (Ivy's and her mom's, Dec 20)
  let ours = false; try { if (/[?&]maker\b/.test(location.search)) localStorage.frogMaker = "1";
    if (!localStorage.frogSeen) { localStorage.frogSeen = "1"; if (+(localStorage.frogPlanet || 1) > 1) localStorage.frogMaker = "1"; }
    ours = localStorage.frogMaker === "1"; } catch (e) {}
  if (navigator.webdriver) ours = true;      /* a browser driven by a test script (Iris's checks) is ours, never a visitor */
  const sid = (Math.random().toString(36).slice(2) + "xxxxxxxxxx").replace(/[^a-z0-9]/g, "x").slice(0, 10);
  /* this browser keeps a list of its own last 40 visit ids, ON THE DEVICE ONLY. It is sent once, and only if the browser is marked ours by
     the hold below, so earlier visits from it can be moved under "ours" (Ivy, Dec 20: "Will you know retroactive?"). A visitor's list is never sent. */
  let mySids = []; try { mySids = JSON.parse(localStorage.frogSids || "[]"); } catch (e) {} mySids.push(sid); mySids = mySids.slice(-40); try { localStorage.frogSids = JSON.stringify(mySids); } catch (e) {}
  const t0 = performance.now(), T = () => Math.round((performance.now() - t0) / 100) / 10;
  const where = /itch\.(io|zone)$/.test(location.hostname) ? "itch" : /locomot\.io$/.test(location.hostname) ? "site" : location.hostname || "local";
  const kind = matchMedia("(pointer: coarse)").matches ? "phone" : "pc";
  let q = [], began = false;
  function add(e) { if (on) q.push([T(), ...e]); }
  function send(final) {
    if (!on || !began || !q.length) return;
    const body = JSON.stringify({ sid, game: "frogplanet", where, kind, ours, screen: innerWidth + "x" + innerHeight, ev: q.splice(0) });
    try { fetch(URL_, { method: "POST", mode: "no-cors", keepalive: !!final, headers: { "Content-Type": "text/plain" }, body }); } catch (e) {}
  }
  // the tick box, in her words, until the first hop
  const box = document.createElement("label");
  box.style.cssText = "position:fixed;left:50%;bottom:calc(44px + env(safe-area-inset-bottom));transform:translateX(-50%);z-index:5;" +
    "font:500 13px 'Helvetica Neue',Helvetica,Arial,sans-serif;color:#141414;background:#f2ebddee;padding:5px 9px;border:2px solid #141414;white-space:nowrap;user-select:none";
  box.innerHTML = '<input type="checkbox" style="vertical-align:middle;margin:0 6px 0 0">Help the dev make the game better';
  const cb = box.querySelector("input"); cb.checked = on;
  const setOn = v => { on = !!v; cb.checked = on; try { localStorage[KEY] = on ? "1" : "0"; } catch (e) {} if (!on) q = []; };
  cb.addEventListener("change", () => setOn(cb.checked));
  ["pointerdown", "pointerup", "pointercancel", "touchstart", "touchend", "mousedown", "click", "wheel", "keydown", "keyup"].forEach(n => box.addEventListener(n, e => e.stopPropagation()));
  /* THIS ONE IS OURS (Ivy, Dec 20, about a 26-minute visit on itch: "I don't know if that was me or not"): inside itch's frame nothing tells our
     browsers from a visitor's. Press and HOLD this box for a second and a half, once per browser: it is marked ours for good (also on itch). */
  let holdT = 0, marked = false; const txt = box.lastChild;
  box.addEventListener("pointerdown", () => { clearTimeout(holdT); holdT = setTimeout(() => { marked = true; ours = true; try { localStorage.frogMaker = "1"; } catch (e) {} txt.textContent = "this browser is ours now";
    try { fetch(URL_, { method: "POST", mode: "no-cors", headers: { "Content-Type": "text/plain" }, body: JSON.stringify({ sid, game: "frogplanet", where, kind, ours: true, screen: innerWidth + "x" + innerHeight, ev: [[T(), "mine", ...mySids]] }) }); } catch (e) {} }, 1500); });
  ["pointerup", "pointercancel", "pointerleave"].forEach(n => box.addEventListener(n, () => clearTimeout(holdT)));
  box.addEventListener("click", e => { if (marked) { e.preventDefault(); marked = false; } }, true);
  if (ours) txt.textContent = "Help the dev make the game better (ours)";
  if (document.body) document.body.appendChild(box); else addEventListener("DOMContentLoaded", () => document.body.appendChild(box));
  window.__playlog = { get on() { return on; }, set on(v) { setOn(v); }, sid, ours, get queued() { return q.length; } };
  // watch the game
  let pG = null, pLevel = 0, pTile = null, hops = 0, tStart = 0, pDead = false, pStars = 0, pCred = false, pArrive = null;
  setInterval(() => {
    const G = window.__G && window.__G(); if (!G || !G.you) return;
    box.style.display = began ? "none" : "";
    if (G !== pG || G.level !== pLevel || G.arriveAt !== pArrive) {      // a new game object, a new planet, or the same planet laid again
      /* A CLEAR is the planet number going up by one without a death (Dec 20: the old check, "all stars got", fired after the game had already moved on, so every clear was written against the NEXT planet with 0 s and 0 hops) */
      if (began && pG && G.level === pLevel + 1 && !pDead) add(["won", pLevel, Math.round(T() - tStart), hops]);
      if (began) add(["planet", G.level, G.banner || ""]);
      pG = G; pLevel = G.level; pArrive = G.arriveAt; pTile = G.you.i; hops = 0; tStart = T(); pDead = false; pStars = 0;
    }
    if (G.you.i !== pTile) { pTile = G.you.i; hops++; if (!began) { began = true; add(["planet", G.level, G.banner || ""]); } }
    if (G.dead && !pDead) { pDead = true; const y = G.you.i, e = G.enemies.find(e => e.i === y);
      const cause = G.splash != null ? "water" : e ? ({ guard: "guard", hunter: "hunter", boomer: "kamikaze" })[e.kind] || e.kind : (G.snakes || []).some(s => s.segs[0] === y) ? "snake" : "blast";
      add(["dead", G.level, cause, Math.round(T() - tStart), hops]); send(false); }
    const cr = !!(window.__credits && window.__credits()); if (cr && !pCred) add(["credits"]); pCred = cr;
  }, 250);
  setInterval(() => send(false), 5000);
  document.addEventListener("visibilitychange", () => { add([document.hidden ? "hide" : "show"]); if (document.hidden) send(true); });
  addEventListener("pagehide", () => send(true));
})();
