# Hutsune · Hutsuneak bete

Hutsune detecta plazas de aparcamiento libres en las calles de Bilbao a partir de las **cámaras de tráfico públicas** del Ayuntamiento de Bilbao (GeoBilbao) y un modelo de **visión artificial** (YOLOv8).

- **Web**: bilingüe, euskera por defecto y castellano.
- **API abierta** (JSON):
  - `api/v1/kamerak.json`: cámaras analizadas y plazas libres.
  - `api/v1/kamerak/{id}.json`: estado de cada plaza (libre u ocupada) con su polígono en la imagen.
- **Análisis en directo**: la web pide la imagen actual a través de un intermediario en Cloudflare (`cloudflare/worker.js`) y la analiza en el propio dispositivo con YOLOv8n (ONNX Runtime Web). La dirección del intermediario se configura en `site/config.js`.
- **API**: se actualiza cada 10 minutos mediante GitHub Actions (YOLOv8s).
- **Privacidad**: las imágenes se analizan en memoria y no se guardan; no se leen matrículas ni se identifica a nadie.

## Cómo funciona
1. `pipeline/detect.py` descarga la imagen actual de cada cámara configurada en `pipeline/cameras.json`.
2. El modelo detecta vehículos. Cada plaza (polígono dibujado una vez por cámara) se marca como ocupada si la huella de un vehículo cubre al menos el 30 %.
3. El resultado se publica como API estática y la web lo muestra sobre la imagen en directo.

## Datos
- Cámaras de tráfico de Bilbao en tiempo real: Ayuntamiento de Bilbao, CC BY 3.0 ES.
- API de tráfico: Gobierno Vasco (Open Data Euskadi).
- Mapa base: © colaboradores de OpenStreetMap (ODbL).

Prototipo presentado a los Premios Open Data Euskadi 2026. El semáforo de parkings, la previsión y las plazas especiales usan datos de ejemplo.
