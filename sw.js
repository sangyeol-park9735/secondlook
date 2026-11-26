// App-shell cache so SecondLook opens offline. The model files are cached separately by transformers.js (Cache API).
const CACHE = 'secondlook-v1';
const SHELL = ['./', 'index.html', 'style.css', 'app.js', 'manifest.webmanifest', 'data/probe.json', 'data/traps.json',
  'data/rules/us_single_stream.json', 'data/rules/seoul.json', 'eval/eval_report.json'];
self.addEventListener('install', (e) => e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL))));
self.addEventListener('fetch', (e) => {
  const url = new URL(e.request.url);
  if (url.origin !== location.origin) return;
  e.respondWith(fetch(e.request).then((r) => { const copy = r.clone(); caches.open(CACHE).then((c) => c.put(e.request, copy)); return r; })
    .catch(() => caches.match(e.request)));
});
