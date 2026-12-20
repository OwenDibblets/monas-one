/* monas one: push notifications only. No caching, no fetch handler. */
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));

self.addEventListener('push', (event) => {
  let d = {};
  try { d = event.data ? event.data.json() : {}; } catch (_) {}
  const title = String(d.title || 'monas');
  const opts = {
    body: String(d.body || ''),
    tag: d.tag || d.kind || 'monas',
    icon: '/ui/brand/app-icon-192.png',
    badge: '/ui/brand/app-icon-192.png',
    data: { url: typeof d.url === 'string' && d.url.startsWith('/') ? d.url : '/', kind: d.kind || '' },
    renotify: d.kind === 'task',
  };
  // A visible, focused window already shows the reply. (The hub avoids pushing in that case; this covers a race.)
  event.waitUntil(self.clients.matchAll({ type: 'window', includeUncontrolled: true }).then((list) => {
    if (d.kind === 'reply' && list.some((c) => c.visibilityState === 'visible' && c.focused)) return;
    return self.registration.showNotification(title, opts);   // iOS needs a visible notification for every push
  }));
});

self.addEventListener('notificationclick', (event) => {
  event.notification.close();
  const url = (event.notification.data && event.notification.data.url) || '/';
  event.waitUntil(self.clients.matchAll({ type: 'window', includeUncontrolled: true }).then((list) => {
    const mine = list.find((c) => new URL(c.url).origin === self.location.origin);
    if (mine) {
      mine.postMessage({ type: 'monas-goto', url });
      return mine.focus();
    }
    return self.clients.openWindow(url);
  }));
});

self.addEventListener('pushsubscriptionchange', (event) => {
  event.waitUntil((async () => {
    try {
      const k = await (await fetch('/api/push/key')).json();
      if (!k.public_key) return;
      const pad = '='.repeat((4 - (k.public_key.length % 4)) % 4);
      const raw = atob((k.public_key + pad).replace(/-/g, '+').replace(/_/g, '/'));
      const key = Uint8Array.from(raw, (c) => c.charCodeAt(0));
      const sub = await self.registration.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: key });
      await fetch('/api/push/subscribe', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ subscription: sub.toJSON(), device_label: 'Device' }) });
    } catch (_) {}
  })());
});
