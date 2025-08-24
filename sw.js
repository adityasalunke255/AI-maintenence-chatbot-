const CACHE_NAME = 'maint-ai-v2';
const ASSETS = [
  '/',
  '/website.html',
  '/chat.html',
  '/machines.html',
  '/tickets.html',
  '/analytics.html',
  '/about.html',
  '/assets/animations.css',
  '/assets/ui.js',
  '/manifest.webmanifest'
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(ASSETS))
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then(keys => Promise.all(keys.filter(k => k !== CACHE_NAME).map(k => caches.delete(k))))
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return; 
  event.respondWith(
    caches.match(req).then(cacheRes => cacheRes || fetch(req).then(netRes => {
      const copy = netRes.clone();
      caches.open(CACHE_NAME).then(cache => cache.put(req, copy)).catch(()=>{});
      return netRes;
    }).catch(()=> cacheRes))
  );
});


