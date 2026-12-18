"""Comprobación de que la cámara sigue mirando al mismo sitio (algunas cámaras giran).
Firma de bordes de la imagen reducida; se compara con la de referencia por correlación."""
import numpy as np
from PIL import Image

def _blur(a, s=2.0):
    r = int(3 * s); x = np.arange(-r, r + 1); k = np.exp(-x**2 / (2 * s * s)); k /= k.sum()
    a = np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode='edge'), k, 'valid'), 1, a)
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode='edge'), k, 'valid'), 0, a)

def firma(im):
    a = np.asarray(im.convert('L').resize((160, 90), Image.BILINEAR), dtype=np.float32)
    e = np.abs(np.diff(a, axis=1))[:-1, :] + np.abs(np.diff(a, axis=0))[:, :-1]
    e = _blur(e); e = np.minimum(e, np.percentile(e, 95))
    e = e[:88, :158].reshape(44, 2, 79, 2).mean((1, 3))
    return (e - e.mean()) / (e.std() + 1e-6)

def parecido(a, b):
    a = np.asarray(a, dtype=np.float32); b = np.asarray(b, dtype=np.float32)
    a = (a - a.mean()) / (a.std() + 1e-6); b = (b - b.mean()) / (b.std() + 1e-6)
    return float((a * b).mean())

UMBRAL = 0.18
