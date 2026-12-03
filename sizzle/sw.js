// Cache the whole game on first run, then never need the network again.
//
// This is not an optimisation. A Trusted Web Activity IS Chrome, and a TWA with
// no connection shows an error page instead of a game -- so for something people
// play on a bus, the service worker is the difference between an app and a
// bookmark. It also means the host only has to be up ONCE per player, which
// matters when the origin is a tunnel to a desktop that gets turned off.
//
// Cache-first, because every byte here is content-addressed by the version
// below: nothing is ever edited in place, a new build is a new CACHE name, and
// the old one is deleted on activate. Stale content is impossible; the only
// failure mode is downloading twice.
const CACHE = 'sizzle-eggno-5';

const SHELL = [
  './',
  './index.html',
  './manifest.webmanifest',
  './js/art/bacon.js',
  './js/art/burnt.js',
  './js/art/butter.js',
  './js/art/egg.js',
  './js/art/finish.js',
  './js/art/font.js',
  './js/art/font_data.js',
  './js/art/fug.js',
  './js/art/hash.js',
  './js/art/material.js',
  './js/art/omelette.js',
  './js/art/pancake.js',
  './js/art/plate.js',
  './js/art/plate_data.js',
  './js/art/sauce.js',
  './js/art/shell.js',
  './js/art/steam.js',
  './js/art/till_readout.js',
  './js/art/tube.js',
  './js/buf.js',
  './js/dish.js',
  './js/food.js',
  './js/gl/shade.glsl.js',
  './js/music.js',
  './js/ports.js',
  './js/renderer.js',
  './js/sim/dance.js',
  './js/sim/diner.js',
  './js/sim/flame.js',
  './js/sim/gasline.js',
  './js/sim/grate.js',
  './js/sim/light.js',
  './js/sim/line.js',
  './js/sim/links.js',
  './js/sim/lungs.js',
  './js/sim/mastery.js',
  './js/sim/pan.js',
  './js/sim/pointer.js',
  './js/sim/progress.js',
  './js/sim/sauce.js',
  './js/sim/scale.js',
  './js/sim/store.js',
  './js/sim/stove.js',
  './js/sim/strip.js',
  './js/sim/till.js',
  './js/sim/toss.js',
  './js/sound.js',
  './assets/light/light.json',
  './assets/pan/pan.json',
  './manifest.json',
];

self.addEventListener('install', (e) => {
  e.waitUntil((async () => {
    const c = await caches.open(CACHE);
    // The light maps and pan G-buffers are listed by the manifests rather than
    // here, so adding a burner never means remembering to edit this file.
    const extra = [];
    try {
      const lm = await (await fetch('./assets/light/light.json')).json();
      extra.push(...Object.values(lm.layouts).flatMap(
        (l) => ['./assets/light/' + l.amb, ...l.lm.map((f) => './assets/light/' + f)]));
      const pm = await (await fetch('./assets/pan/pan.json')).json();
      extra.push(...Object.values(pm.pans).flatMap(
        (d) => [d.normal, d.height, d.floor].filter(Boolean).map((f) => './assets/pan/' + f)));
    } catch (err) { /* first run offline: the fetch below will fill it in */ }
    await c.addAll([...new Set([...SHELL, ...extra])]);
    self.skipWaiting();
  })());
});

self.addEventListener('activate', (e) => {
  e.waitUntil((async () => {
    for (const k of await caches.keys()) if (k !== CACHE) await caches.delete(k);
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', (e) => {
  if (e.request.method !== 'GET') return;
  e.respondWith((async () => {
    const hit = await caches.match(e.request);
    if (hit) return hit;
    const res = await fetch(e.request);
    // anything we reach for and did not list gets kept too
    if (res && res.ok && new URL(e.request.url).origin === location.origin) {
      const c = await caches.open(CACHE);
      c.put(e.request, res.clone());
    }
    return res;
  })());
});
