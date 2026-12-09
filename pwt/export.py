"""Pack pipeline outputs as compact binary files for the WebGL twin."""
from __future__ import annotations

import json

import numpy as np
from PIL import Image
from scipy.ndimage import zoom

from .config import WEB


def block(a: np.ndarray, f: int, how=np.nanmean) -> np.ndarray:
    *lead, n, m = a.shape
    b = a.reshape(*lead, n // f, f, m // f, f)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return how(how(b, axis=-1), axis=-2)


def write(name: str, arr: np.ndarray, width: int = 1024):
    """Pack the raw little-endian bytes of `arr` losslessly into an RGB PNG (3 bytes per pixel).

    Static hosts that only serve web media types can then carry any numeric array; the page
    decodes it with createImageBitmap(colorSpaceConversion: 'none') and getImageData.
    """
    raw = np.frombuffer(np.ascontiguousarray(arr).tobytes(), np.uint8)
    h = -(-len(raw) // (3 * width))
    buf = np.zeros(h * width * 3, np.uint8)
    buf[:len(raw)] = raw
    png = name.rsplit(".", 1)[0] + ".png"
    Image.fromarray(buf.reshape(h, width, 3), "RGB").save(WEB / png, optimize=True)
    (WEB / name).unlink(missing_ok=True)
    return {"file": png, "dtype": str(arr.dtype), "shape": list(arr.shape), "bytes": int(len(raw))}


def int16_mm(a: np.ndarray) -> np.ndarray:
    """0.1 mm units, NaN -> -32768."""
    out = np.clip(np.round(a * 10), -32767, 32767)
    return np.where(np.isfinite(a), out, -32768).astype("<i2")


def u8(a: np.ndarray, lo=0.0, hi=1.0) -> np.ndarray:
    return np.clip(np.round((np.nan_to_num(a, nan=lo) - lo) / (hi - lo) * 255), 0, 255).astype("u1")


def texture(rgb: np.ndarray, z: np.ndarray, res: float, out_px: int = 2048):
    """Sentinel-2 true colour, gamma-stretched, multiplied by a multi-directional lidar hillshade."""
    gy, gx = np.gradient(z, res)
    shade = np.zeros_like(z)
    for az, w in ((315, .5), (270, .2), (0, .15), (225, .15)):
        a = np.radians(az); alt = np.radians(40)
        lx, ly = np.sin(a) * np.cos(alt), np.cos(a) * np.cos(alt)
        shade += w * np.clip((-gx * lx + gy * ly + np.sin(alt)) / np.sqrt(1 + gx ** 2 + gy ** 2), 0, 1)
    shade = 0.35 + 0.85 * shade
    col = zoom(np.nan_to_num(rgb), (z.shape[0] / rgb.shape[0], z.shape[1] / rgb.shape[1], 1), order=1)
    col = np.clip(col / np.percentile(col, 99.5), 0, 1) ** 0.75
    img = np.clip(col * shade[..., None], 0, 1)
    Image.fromarray((img * 255).astype("u1")).resize((out_px, out_px), Image.LANCZOS).save(
        WEB / "texture.jpg", quality=86, optimize=True)


def meta(obj: dict):
    (WEB / "meta.json").write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")
