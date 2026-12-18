"""Hutsune: lee las cámaras públicas, detecta vehículos con IA y decide qué plazas están libres.
Escribe la API estática en site/api/v1/. Las imágenes se analizan en memoria y no se guardan."""
import json, io, sys, time, datetime, urllib.request, pathlib
from PIL import Image
from vista import firma, parecido, UMBRAL
import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parent.parent
CFG = json.load(open(ROOT / 'pipeline' / 'cameras.json'))
OUT = ROOT / 'site' / 'api' / 'v1'
IMG = 'https://www.geobilbao.eus/geobilbao/api/cameraImage/GEOBILBAO_CamarasMunicipales/{}'
VEH = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}

def in_poly(x, y, p):
    c = False; j = len(p) - 1
    for i in range(len(p)):
        xi, yi = p[i]; xj, yj = p[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi: c = not c
        j = i
    return c

def coverage(p, b):
    """Fracción de la plaza cubierta por la parte baja (huella en el suelo) de un vehículo."""
    xs = [q[0] for q in p]; ys = [q[1] for q in p]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    fy = b[1] + (b[3] - b[1]) * 0.4
    step = max(2, round(min(x1 - x0, y1 - y0) / 12)); tot = hit = 0
    for x in range(int(x0), int(x1) + 1, step):
        for y in range(int(y0), int(y1) + 1, step):
            if not in_poly(x, y, p): continue
            tot += 1
            if b[0] <= x <= b[2] and fy <= y <= b[3]: hit += 1
    return hit / tot if tot else 0

class CameraMoved(Exception):
    """La cámara apunta a otro sitio: no se dan cifras."""

def sun_altitude(lat=43.26, lon=-2.94, t=None):
    import math
    t = t or datetime.datetime.now(datetime.timezone.utc)
    day = t.timetuple().tm_yday; rad = math.pi / 180
    decl = -23.44 * math.cos(2 * math.pi * (day + 10) / 365)
    ha = (t.hour + t.minute / 60 - 12) * 15 + lon
    return math.asin(math.sin(lat*rad)*math.sin(decl*rad) + math.cos(lat*rad)*math.cos(decl*rad)*math.cos(ha*rad)) / rad

def fetch(cid):
    req = urllib.request.Request(IMG.format(cid), headers={'User-Agent': 'Hutsune/1.0 (datos abiertos)'})
    with urllib.request.urlopen(req, timeout=30) as r:
        return Image.open(io.BytesIO(r.read())).convert('RGB')

def detect(sess, im, conf=0.25, iou=0.5):
    """YOLOv8 (ONNX, 1280 px). Devuelve cajas [x0,y0,x1,y1] de vehículos en píxeles de 1280x720."""
    S = 1280; r = min(S / im.width, S / im.height)
    nw, nh = round(im.width * r), round(im.height * r)
    canvas = Image.new('RGB', (S, S), (114, 114, 114)); px, py = (S - nw) // 2, (S - nh) // 2
    canvas.paste(im.resize((nw, nh), Image.BILINEAR), (px, py))
    x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0].T  # (N, 84)
    cls = out[:, 4:]; ids = cls.argmax(1); sc = cls.max(1)
    keep = (sc >= conf) & np.isin(ids, list(VEH)); out, sc = out[keep], sc[keep]
    cx, cy, w, h = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    b = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    order = sc.argsort()[::-1]; pick = []
    while order.size:
        i = order[0]; pick.append(i)
        xx0 = np.maximum(b[i, 0], b[order[1:], 0]); yy0 = np.maximum(b[i, 1], b[order[1:], 1])
        xx1 = np.minimum(b[i, 2], b[order[1:], 2]); yy1 = np.minimum(b[i, 3], b[order[1:], 3])
        inter = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
        ar = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        order = order[1:][inter / (ar[i] + ar[order[1:]] - inter + 1e-9) < iou]
    sx, sy = 1280 / im.width, 720 / im.height
    return [[(b[i, 0] - px) / r * sx, (b[i, 1] - py) / r * sy, (b[i, 2] - px) / r * sx, (b[i, 3] - py) / r * sy] for i in pick]

def main():
    sess = ort.InferenceSession(str(ROOT / 'pipeline' / 'yolov8s.onnx'), providers=['CPUExecutionProvider'])
    now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
    OUT.joinpath('kamerak').mkdir(parents=True, exist_ok=True)
    summary = []
    night = sun_altitude() < -2  # de noche: umbral más bajo y solo cámaras fiables con poca luz
    for cam in CFG['cameras']:
        cid = cam['id']; rec = {k: cam[k] for k in ('id', 'name', 'lat', 'lon')}
        if night and cam.get('night_ok') is False:
            rec.update(status='night', analysed=now.isoformat(), free=None, spaces=[])
            json.dump(rec, open(OUT / 'kamerak' / f'{cid}.json', 'w'), ensure_ascii=False, indent=1)
            summary.append({k: rec.get(k) for k in ('id', 'name', 'lat', 'lon', 'status', 'free', 'total', 'analysed')})
            print(cid, 'night'); continue
        try:
            # Dos imágenes separadas unos segundos: una plaza solo cuenta como libre si lo está en ambas
            # (evita contar como libre un hueco por el que pasa o maniobra un coche).
            states = []
            for k in range(2):
                if k: time.sleep(8)
                im = fetch(cid)
                if k == 0 and cam.get('ref') and parecido(cam['ref'], firma(im)) < UMBRAL:
                    raise CameraMoved()
                boxes = detect(sess, im, conf=0.1 if night else 0.25)
                states.append([max([coverage(p, b) for b in boxes] + [0]) < 0.3 for p in cam['slots']])
            spaces = [{'id': f'{cid}-{i+1}', 'state': 'free' if states[0][i] and states[1][i] else 'occupied', 'polygon': p}
                      for i, p in enumerate(cam['slots'])]
            free = sum(s['state'] == 'free' for s in spaces)
            rec.update(status='ok', analysed=now.isoformat(), free=free, occupied=len(spaces) - free,
                       total=len(spaces), vehicles_detected=len(boxes), spaces=spaces)
        except CameraMoved:
            rec.update(status='moved', analysed=now.isoformat(), free=None, spaces=[])
        except Exception as e:
            rec.update(status='error', analysed=now.isoformat(), error=type(e).__name__, free=None, spaces=[])
        json.dump(rec, open(OUT / 'kamerak' / f'{cid}.json', 'w'), ensure_ascii=False, indent=1)
        summary.append({k: rec.get(k) for k in ('id', 'name', 'lat', 'lon', 'status', 'free', 'total', 'analysed')})
        print(cid, rec.get('status'), rec.get('free'), '/', rec.get('total'))
    json.dump({'source': 'Ayuntamiento de Bilbao · GeoBilbao (CC BY 3.0 ES)', 'generated': now.isoformat(),
               'model': 'YOLOv8s (COCO)', 'cameras': summary}, open(OUT / 'kamerak.json', 'w'), ensure_ascii=False, indent=1)

if __name__ == '__main__':
    main()
