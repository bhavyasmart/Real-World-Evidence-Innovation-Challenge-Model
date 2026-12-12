"""One reader interface for every image type: SVS/NDPI/SCN/MRXS (OpenSlide), TIFF (tifffile), PNG/JPG (PIL), arrays."""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


class SlideReader:
    path: str = ""
    width: int
    height: int
    mpp: float | None
    level_dimensions: list
    level_downsamples: list

    # ---- to implement -------------------------------------------------
    def _read(self, x: int, y: int, w: int, h: int, level: int) -> np.ndarray:
        raise NotImplementedError

    def metadata(self) -> dict:
        return {}

    def close(self) -> None:
        pass

    # ---- shared -------------------------------------------------------
    def read_region(self, x: int, y: int, w: int, h: int, level: int = 0) -> np.ndarray:
        """RGB uint8. (x, y) in level-0 pixels, (w, h) in pixels of `level`. Out-of-slide areas are white."""
        return self._read(int(x), int(y), int(w), int(h), int(level))

    def best_level(self, downsample: float) -> int:
        best = 0
        for i, d in enumerate(self.level_downsamples):
            if d <= downsample * 1.01:
                best = i
        return best

    def thumbnail(self, max_dim: int = 2048) -> tuple[np.ndarray, float]:
        """Returns (rgb, downsample relative to level 0)."""
        ds_target = max(self.width, self.height) / max_dim
        if ds_target <= 1:
            return self.read_region(0, 0, self.width, self.height, 0), 1.0
        level = self.best_level(ds_target)
        ds_l = self.level_downsamples[level]
        lw, lh = self.level_dimensions[level]
        rest = ds_target / ds_l
        out_w, out_h = max(1, int(round(lw / rest))), max(1, int(round(lh / rest)))
        if lw * lh <= 80_000_000:
            img = self.read_region(0, 0, lw, lh, level)
            img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
        else:  # huge single-level image: stream in strips
            img = np.zeros((out_h, out_w, 3), np.uint8)
            strip = 2048
            for y in range(0, lh, strip):
                hh = min(strip, lh - y)
                piece = self.read_region(0, int(y * ds_l), lw, hh, level)
                y0, y1 = int(round(y / rest)), min(out_h, int(round((y + hh) / rest)))
                if y1 > y0:
                    img[y0:y1] = cv2.resize(piece, (out_w, y1 - y0), interpolation=cv2.INTER_AREA)
        return img, self.width / out_w

    def read_tile(self, x: int, y: int, size: int, target_mpp: float) -> np.ndarray:
        """A size x size tile at `target_mpp`; (x, y) is the level-0 top-left corner."""
        scale = 1.0 if not self.mpp else target_mpp / self.mpp
        win = size * scale
        level = self.best_level(scale)
        ds = self.level_downsamples[level]
        w_l = max(1, int(round(win / ds)))
        img = self._read(int(x), int(y), w_l, w_l, level)
        if img.shape[0] != size or img.shape[1] != size:
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        return img

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class OpenSlideReader(SlideReader):
    def __init__(self, path: str | Path, assumed_mpp: float | None = None):
        import openslide
        self.path = str(path)
        self._s = openslide.OpenSlide(self.path)
        self.width, self.height = self._s.dimensions
        self.level_dimensions = list(self._s.level_dimensions)
        self.level_downsamples = [float(d) for d in self._s.level_downsamples]
        p = self._s.properties
        try:
            self.mpp = float(p.get("openslide.mpp-x") or p.get("aperio.MPP"))
        except (TypeError, ValueError):
            self.mpp = assumed_mpp

    def _read(self, x, y, w, h, level):
        im = self._s.read_region((x, y), level, (w, h))
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        return np.asarray(bg)

    def metadata(self):
        p = self._s.properties
        return {
            "vendor": p.get("openslide.vendor"),
            "scanner": p.get("aperio.ScanScope ID") or p.get("hamamatsu.SourceLens") or p.get("openslide.vendor"),
            "objective": p.get("openslide.objective-power"),
            "scan_date": p.get("aperio.Date"),
        }

    def close(self):
        self._s.close()


def _to_rgb_uint8(a: np.ndarray, axes: str | None = None) -> np.ndarray:
    a = np.asarray(a)
    if axes and a.ndim == 3 and axes.upper().startswith("S") and a.shape[0] in (1, 3, 4):
        a = np.moveaxis(a, 0, -1)
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    if a.shape[-1] == 1:
        a = np.repeat(a, 3, -1)
    a = a[..., :3]
    if a.dtype == np.uint16:
        a = (a >> 8).astype(np.uint8)
    elif a.dtype != np.uint8:
        a = a.astype(np.float32).clip(0, 255).astype(np.uint8)
    return a


class ArrayReader(SlideReader):
    """In-memory image acting like a slide (also used by PNG/JPG and tests)."""

    def __init__(self, arr: np.ndarray, mpp: float | None = None, path: str = "", meta: dict | None = None):
        self._a = _to_rgb_uint8(arr)
        self.path = path
        self.height, self.width = self._a.shape[:2]
        self.mpp = mpp
        self.level_dimensions = [(self.width, self.height)]
        self.level_downsamples = [1.0]
        self._meta = meta or {}

    def _read(self, x, y, w, h, level):
        ds = self.level_downsamples[level]
        if ds != 1:
            raise ValueError("ArrayReader has a single level")
        out = np.full((h, w, 3), 255, np.uint8)
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, self.width), min(y + h, self.height)
        if x1 > x0 and y1 > y0:
            out[y0 - y:y1 - y, x0 - x:x1 - x] = self._a[y0:y1, x0:x1]
        return out

    def metadata(self):
        return self._meta


class PILReader(ArrayReader):
    def __init__(self, path: str | Path, assumed_mpp: float | None = None):
        im = Image.open(path).convert("RGB")
        mpp = assumed_mpp
        dpi = im.info.get("dpi")
        if dpi and dpi[0] and dpi[0] > 1:
            mpp = 25400.0 / dpi[0] if (assumed_mpp is None) else assumed_mpp
        super().__init__(np.asarray(im), mpp=mpp, path=str(path), meta={"vendor": "image"})


class TiffReader(SlideReader):
    """Generic (tiled or striped) TIFF via tifffile; uses zarr for region reads when available."""

    def __init__(self, path: str | Path, assumed_mpp: float | None = None):
        import tifffile
        self.path = str(path)
        self._tf = tifffile.TiffFile(self.path)
        series = self._tf.series[0]
        self._levels = list(getattr(series, "levels", None) or [series])
        self._axes = series.axes
        self._cache: dict = {}
        self.level_dimensions, self.level_downsamples = [], []
        for lv in self._levels:
            ax = lv.axes
            h = lv.shape[ax.index("Y")]
            w = lv.shape[ax.index("X")]
            self.level_dimensions.append((w, h))
        w0, h0 = self.level_dimensions[0]
        self.width, self.height = w0, h0
        self.level_downsamples = [w0 / w for w, _ in self.level_dimensions]
        self.mpp = self._mpp_from_tags() or assumed_mpp

    def _mpp_from_tags(self):
        try:
            page = self._tf.pages[0]
            xr = page.tags["XResolution"].value
            unit = page.tags["ResolutionUnit"].value
            res = xr[0] / xr[1]
            unit = int(getattr(unit, "value", unit))
            if res <= 1:
                return None
            return {2: 25400.0 / res, 3: 10000.0 / res}.get(unit)
        except Exception:
            return None

    def _array(self, level: int):
        if level in self._cache:
            return self._cache[level]
        arr = None
        try:
            import zarr
            store = self._tf.series[0].aszarr(level=level)
            arr = zarr.open(store, mode="r")
        except Exception:
            arr = None
        if arr is None:
            warnings.warn("zarr unavailable: loading full TIFF level into memory")
            arr = self._levels[level].asarray()
        self._cache[level] = arr
        return arr

    def _read(self, x, y, w, h, level):
        ds = self.level_downsamples[level]
        lw, lh = self.level_dimensions[level]
        x_l, y_l = int(round(x / ds)), int(round(y / ds))
        arr = self._array(level)
        ax = self._levels[level].axes
        out = np.full((h, w, 3), 255, np.uint8)
        x0, y0 = max(x_l, 0), max(y_l, 0)
        x1, y1 = min(x_l + w, lw), min(y_l + h, lh)
        if x1 <= x0 or y1 <= y0:
            return out
        sl = [slice(None)] * len(ax)
        sl[ax.index("Y")] = slice(y0, y1)
        sl[ax.index("X")] = slice(x0, x1)
        piece = np.asarray(arr[tuple(sl)])
        order = [c for c in ax if c in "YXS"]
        keep = [i for i, c in enumerate(ax) if c in "YXS"]
        piece = piece.reshape([piece.shape[i] for i in keep]) if len(keep) != piece.ndim else piece
        piece = _to_rgb_uint8(piece, "".join(order))
        out[y0 - y_l:y1 - y_l, x0 - x_l:x1 - x_l] = piece
        return out

    def metadata(self):
        return {"vendor": "tiff"}

    def close(self):
        self._tf.close()


def open_slide(path: str | Path, assumed_mpp: float | None = 0.25) -> SlideReader:
    """Open any supported image. Tries OpenSlide first for slide formats, then falls back."""
    path = Path(path)
    ext = path.suffix.lower()
    errors = []
    if ext in (".png", ".jpg", ".jpeg", ".bmp"):
        return PILReader(path, assumed_mpp)
    try:
        return OpenSlideReader(path, assumed_mpp)
    except Exception as e:
        errors.append(f"openslide: {e}")
    if ext in (".tif", ".tiff", ".svs", ".btf"):
        try:
            return TiffReader(path, assumed_mpp)
        except Exception as e:
            errors.append(f"tifffile: {e}")
    try:
        return PILReader(path, assumed_mpp)
    except Exception as e:
        errors.append(f"PIL: {e}")
    raise IOError(f"Cannot open {path}: " + " | ".join(errors))
