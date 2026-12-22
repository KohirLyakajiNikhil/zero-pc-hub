'use strict';

// Minimal zero-dependency fullstack server: static UI in ./public + JSON API +
// file-backed storage in ./data/items.json. Extend it, or swap in Express/Next/etc.
const http = require('http');
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');

const HOST = process.env.HOST || '127.0.0.1';
const PORT = Number(process.env.PORT || 8100);
const APP_TITLE = '__APP_TITLE__';
const PUBLIC_DIR = path.join(__dirname, 'public');
const DATA_DIR = path.join(__dirname, 'data');
const DATA_FILE = path.join(DATA_DIR, 'items.json');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.ico': 'image/x-icon',
  '.txt': 'text/plain; charset=utf-8',
};

function readItems() {
  try {
    const data = JSON.parse(fs.readFileSync(DATA_FILE, 'utf8'));
    return Array.isArray(data) ? data : [];
  } catch (_) {
    return [];
  }
}

function writeItems(items) {
  fs.mkdirSync(DATA_DIR, { recursive: true });
  fs.writeFileSync(DATA_FILE, JSON.stringify(items, null, 2));
}

function sendJson(res, status, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body),
    'Cache-Control': 'no-store',
  });
  res.end(body);
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let total = 0;
    const chunks = [];
    req.on('data', (chunk) => {
      total += chunk.length;
      if (total > 1048576) {
        reject(new Error('Request body too large'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      if (!chunks.length) return resolve({});
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString('utf8')));
      } catch (_) {
        reject(new Error('Invalid JSON body'));
      }
    });
    req.on('error', reject);
  });
}

function serveStatic(res, pathname) {
  const decoded = decodeURIComponent(pathname);
  const safe = path.normalize(decoded).replace(/^(\.\.[/\\])+/, '');
  let filePath = path.join(PUBLIC_DIR, safe === '/' || safe === '\\' ? 'index.html' : safe);
  if (!filePath.startsWith(PUBLIC_DIR)) return false;
  try {
    if (fs.statSync(filePath).isDirectory()) filePath = path.join(filePath, 'index.html');
    const data = fs.readFileSync(filePath);
    res.writeHead(200, {
      'Content-Type': MIME[path.extname(filePath).toLowerCase()] || 'application/octet-stream',
      'Content-Length': data.length,
    });
    res.end(data);
    return true;
  } catch (_) {
    return false;
  }
}

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, `http://${req.headers.host || 'localhost'}`);
    const pathname = url.pathname;
    const method = req.method || 'GET';

    if (pathname === '/api/health' && method === 'GET') {
      return sendJson(res, 200, {
        ok: true,
        app: APP_TITLE,
        time: new Date().toISOString(),
        uptime_seconds: Math.round(process.uptime()),
      });
    }

    if (pathname === '/api/items' && method === 'GET') {
      return sendJson(res, 200, { ok: true, items: readItems() });
    }

    if (pathname === '/api/items' && method === 'POST') {
      const body = await readBody(req);
      const text = String(body.text || body.title || '').trim();
      if (!text || text.length > 200) {
        return sendJson(res, 400, { ok: false, error: 'Item text is required (max 200 characters)' });
      }
      const items = readItems();
      const item = {
        id: crypto.randomUUID(),
        text,
        done: false,
        created_at: new Date().toISOString(),
      };
      items.push(item);
      writeItems(items);
      return sendJson(res, 201, { ok: true, item, items });
    }

    const itemMatch = pathname.match(/^\/api\/items\/([^/]+)$/);
    if (itemMatch) {
      const id = decodeURIComponent(itemMatch[1]);
      const items = readItems();
      const index = items.findIndex((item) => item.id === id);
      if (index === -1) return sendJson(res, 404, { ok: false, error: 'Item not found' });
      if (method === 'PATCH' || method === 'PUT') {
        const body = await readBody(req);
        if (typeof body.done === 'boolean') items[index].done = body.done;
        if (typeof body.text === 'string' && body.text.trim()) items[index].text = body.text.trim().slice(0, 200);
        writeItems(items);
        return sendJson(res, 200, { ok: true, item: items[index] });
      }
      if (method === 'DELETE') {
        items.splice(index, 1);
        writeItems(items);
        return sendJson(res, 200, { ok: true, items });
      }
    }

    if (pathname.startsWith('/api/')) {
      return sendJson(res, 404, { ok: false, error: 'Not found' });
    }

    if (method === 'GET' && serveStatic(res, pathname)) return;
    if (method === 'GET' && serveStatic(res, '/index.html')) return;
    return sendJson(res, 404, { ok: false, error: 'Not found' });
  } catch (err) {
    return sendJson(res, 500, { ok: false, error: err && err.message ? err.message : 'Server error' });
  }
});

server.listen(PORT, HOST, () => {
  console.log(`${APP_TITLE} listening on http://${HOST}:${PORT}`);
});
