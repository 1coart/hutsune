// Hutsune · intermediario de imágenes (Cloudflare Worker)
// Recoge la imagen actual de una cámara municipal de Bilbao (GeoBilbao) y la entrega a la web
// de Hutsune con permiso para analizarla en el navegador (CORS). No guarda nada.
const SRC = 'https://www.geobilbao.eus/geobilbao/api/cameraImage/GEOBILBAO_CamarasMunicipales/';
const CORS = { 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Methods': 'GET, OPTIONS' };

export default {
  async fetch(req) {
    if (req.method === 'OPTIONS') return new Response(null, { headers: CORS });
    const m = new URL(req.url).pathname.match(/^\/kamera\/(\d{1,3})\.jpg$/);
    if (req.method !== 'GET' || !m) {
      return new Response('Hutsune · /kamera/{id}.jpg', { status: 404, headers: CORS });
    }
    const up = await fetch(SRC + m[1], {
      headers: { 'User-Agent': 'Hutsune/1.0 (datos abiertos)' },
      cf: { cacheTtl: 5, cacheEverything: true },
    });
    const type = up.headers.get('Content-Type') || '';
    if (!up.ok || !type.startsWith('image/')) {
      return new Response('Imagen no disponible', { status: 502, headers: CORS });
    }
    return new Response(up.body, {
      headers: { ...CORS, 'Content-Type': type, 'Cache-Control': 'public, max-age=5' },
    });
  },
};
