// We moved to spandrel.games (Dec 29 2026). Carries what this browser saved here to the same page there, in the part of the link no server sees. If the new address
// does not answer from this device within five seconds, nothing happens and the page plays on here. The other half: ~/projects/pottery/site_serve.py, move_in.
(async () => {
  const NEW = 'https://spandrel.games', to = location.pathname.replace('/index.html', '/') + location.search + location.hash, o = {};
  if (!/(^|\.)locomot\.io$/.test(location.hostname) || window.top !== window) return;
  try {
    const r = await fetch(NEW + '/board/goats', { cache: 'no-store', signal: AbortSignal.timeout(5000) }); if (!r.ok) return;
    for (let i = 0; i < localStorage.length; i++) { const k = localStorage.key(i); o[k] = localStorage.getItem(k); }
    let h = ''; if (Object.keys(o).length) { const z = new Uint8Array(await new Response(new Blob([JSON.stringify(o)]).stream().pipeThrough(new CompressionStream('gzip'))).arrayBuffer()); let b = ''; for (let i = 0; i < z.length; i += 8192) b += String.fromCharCode(...z.subarray(i, i + 8192)); h = btoa(b).split('+').join('-').split('/').join('_').split('=').join(''); }
    if (h.length > 1500000) return;
    location.replace(NEW + '/moved-in#' + encodeURIComponent(to) + '|' + h);
  } catch (e) {}
})();
