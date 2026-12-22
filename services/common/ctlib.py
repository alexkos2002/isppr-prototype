"""Фантоми грудної КТ, моделювання металевих артефактів і детерміновані
замінники моделей аналізу (детекція, сегментація), спільні для pacs-sim,
synthesis і analysis.

Об'єм має форму (Z, Y, X) = (48, 128, 128), розмір вокселя 2.5 x 1.5 x 1.5 мм.
Значення — одиниці Хаунсфілда (HU), обмежені діапазоном [-1024, 3071].
"""
from __future__ import annotations

import io
import numpy as np
from scipy import ndimage as ndi
from skimage.transform import radon, iradon

SHAPE = (48, 128, 128)
SPACING = (2.5, 1.5, 1.5)  # мм: z, y, x
HU_MIN, HU_MAX = -1024.0, 3071.0
MU_WATER = 0.0193          # 1/мм при ~70 кеВ
MU_METAL = 0.45            # 1/мм, сталевий уламок

LOCATIONS = ("cavity", "myocardium", "pericardium", "extracardiac")


def _grid():
    z, y, x = np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij")
    return z, y, x


def _ellipsoid(c, r, grid):
    z, y, x = grid
    return ((z - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((x - c[2]) / r[2]) ** 2 <= 1.0


def make_phantom(seed: int, location: str | None = "myocardium",
                 effusion_ml: float = 0.0, fragment_mm: float = 5.0):
    """Повертає (hu, masks, truth). hu — без артефактів сканування."""
    rng = np.random.default_rng(seed)
    g = _grid()
    z, y, x = g
    hu = np.full(SHAPE, -1000.0, np.float32)
    body = ((y - 64) / 44.0) ** 2 + ((x - 64) / 58.0) ** 2 <= 1
    hu[body] = 50
    lungs = (((y - 62) / 32.0) ** 2 + ((x - 36) / 22.0) ** 2 <= 1) | \
            (((y - 62) / 32.0) ** 2 + ((x - 92) / 22.0) ** 2 <= 1)
    hu[lungs & body] = -820
    spine = ((y - 98) / 9.0) ** 2 + ((x - 64) / 9.0) ** 2 <= 1
    hu[spine] = 700

    jit = rng.normal(0, 1.0, 3)
    c = np.array([24, 58, 68]) + jit
    outer_r = np.array([15, 21, 25])
    outer = _ellipsoid(c, outer_r, g)
    chambers = np.zeros(SHAPE, bool)
    for dc, r in (((0, 4, 9), (9, 10, 10)), ((0, -6, -9), (8, 8, 10)),
                  ((7, 0, 6), (6, 7, 7)), ((7, -4, -8), (6, 6, 7))):
        chambers |= _ellipsoid(c + np.array(dc), np.array(r), g)
    chambers &= outer
    myo = outer & ~chambers
    aorta = (((y - (c[1] - 12)) / 6.0) ** 2 + ((x - (c[2] + 6)) / 6.0) ** 2 <= 1) & (z >= c[0] + 10)

    # перикардіальний випіт: шар між серцем і перикардом
    k = 0
    if effusion_ml > 0:
        vox_ml = np.prod(SPACING) / 1000.0
        cur = outer.copy()
        while True:
            nxt = ndi.binary_dilation(cur)
            if (nxt & ~outer).sum() * vox_ml >= effusion_ml or k > 6:
                break
            cur, k = nxt, k + 1
        effusion = ndi.binary_dilation(outer, iterations=max(k, 1)) & ~outer
    else:
        effusion = np.zeros(SHAPE, bool)
    sac = outer | effusion
    pericardium = ndi.binary_dilation(sac) & ~sac
    fat = ndi.binary_dilation(sac, iterations=4) & ~sac & ~pericardium

    hu[fat & body] = -100
    hu[pericardium] = 45
    hu[effusion] = 10
    hu[myo] = 110
    hu[chambers] = 300
    hu[aorta & ~outer] = 300

    masks = {"blood": chambers | (aorta & ~outer), "myo": myo,
             "pericardium": pericardium, "effusion": effusion}
    fb = np.zeros(SHAPE, bool)
    truth = {"location": location, "effusion_ml": round(float(effusion.sum() * np.prod(SPACING) / 1000), 1),
             "fragments": []}
    if location:
        target = {"cavity": ndi.binary_erosion(chambers, iterations=2),
                  "myocardium": ndi.binary_erosion(myo, iterations=1),
                  "pericardium": pericardium | effusion,
                  "extracardiac": lungs & body & ~ndi.binary_dilation(sac, iterations=6)}[location]
        cand = np.argwhere(target & (z > 8) & (z < 40))
        p = cand[rng.integers(len(cand))]
        rad = np.array([fragment_mm / 2 / SPACING[0], fragment_mm / 2 / SPACING[1],
                        fragment_mm / 2 / SPACING[2]]) * rng.uniform(0.7, 1.3, 3)
        fb = _ellipsoid(p, np.maximum(rad, 0.8), g)
        hu[fb] = HU_MAX
        cm = ndi.center_of_mass(fb)
        truth["fragments"].append({"centroid_mm": [round(float(v * s), 1) for v, s in zip(cm, SPACING)],
                                   "volume_mm3": round(float(fb.sum() * np.prod(SPACING)), 1)})
    masks["fb"] = fb
    return hu, masks, truth


def simulate_scan(hu: np.ndarray, metal: np.ndarray, seed: int = 0,
                  photons: float = 1e5, n_angles: int = 360, jitter_deg: float = 0.3):
    """Фізично обґрунтований синтез артефактів: HU -> mu -> radon -> шум Пуассона,
    фотонне голодування, жорсткість пучка, кутовий джитер -> iradon -> HU.
    Зрізи без металу отримують лише гауссів шум реконструкції."""
    rng = np.random.default_rng(seed)
    out = hu + rng.normal(0, 12, hu.shape).astype(np.float32)
    theta = np.linspace(0.0, 180.0, n_angles, endpoint=False)
    zs = np.where(metal.any(axis=(1, 2)))[0]
    px = SPACING[1]
    for zi in zs:
        mu = np.clip(MU_WATER * (1 + hu[zi] / 1000.0), 0, None)
        mu[metal[zi]] = MU_METAL
        sino = radon(mu * px, theta=theta, circle=True)
        counts = rng.poisson(photons * np.exp(-sino)).astype(np.float64)
        p = -np.log(np.maximum(counts, 1.0) / photons)       # фотонне голодування
        p = p - 0.015 * p ** 2                                 # жорсткість пучка
        th = theta + rng.normal(0, jitter_deg, n_angles)       # кутовий джитер
        rec = iradon(p, theta=th, circle=True, filter_name="ramp") / px
        out[zi] = (rec / MU_WATER - 1.0) * 1000.0
        out[zi][metal[zi]] = HU_MAX
    return np.clip(out, HU_MIN, HU_MAX).astype(np.float32)


# ---------------- аналіз (замінник nnU-Net з тим самим контрактом) ----------------

def detect_foreign_bodies(vol: np.ndarray, thr: float = 2500.0):
    lab, n = ndi.label(vol >= thr)
    res = []
    for i in range(1, n + 1):
        m = lab == i
        nvox = int(m.sum())
        if nvox < 2:
            continue
        cm = ndi.center_of_mass(m)
        vol_mm3 = nvox * float(np.prod(SPACING))
        res.append({"centroid_vox": [float(v) for v in cm],
                    "centroid_mm": [round(float(v * s), 1) for v, s in zip(cm, SPACING)],
                    "volume_mm3": round(vol_mm3, 1),
                    "max_hu": float(vol[m].max()),
                    "kind": "bullet" if vol_mm3 > 400 else "metal_fragment"})
    return res, lab


def segment_heart(vol: np.ndarray, fb_mask: np.ndarray):
    sm = ndi.median_filter(vol, size=3)
    near_metal = ndi.binary_dilation(fb_mask, iterations=2)
    blood = (sm > 200) & (sm < 600) & ~near_metal
    lab, n = ndi.label(blood)
    if n:
        sizes = ndi.sum(blood, lab, range(1, n + 1))
        blood = np.isin(lab, 1 + np.where(sizes > 300)[0])
    myo = (sm > 70) & (sm < 170) & ndi.binary_dilation(blood, iterations=9)
    heart = ndi.binary_closing(blood | myo | (fb_mask & ndi.binary_dilation(blood | myo, iterations=3)),
                               iterations=2)
    heart = ndi.binary_fill_holes(heart)
    myo = myo | (heart & ~blood & (sm < 600))
    effusion = (sm > -15) & (sm < 28) & ndi.binary_dilation(heart, iterations=8) & ~heart
    lab, n = ndi.label(effusion)                      # прибрати дрібні шумові острівці
    if n:
        sizes = ndi.sum(effusion, lab, range(1, n + 1))
        effusion = np.isin(lab, 1 + np.where(sizes >= 200)[0])
    return {"blood": blood, "myo": myo, "heart": heart, "effusion": effusion}


def to_npy_bytes(a: np.ndarray) -> bytes:
    b = io.BytesIO()
    np.save(b, a, allow_pickle=False)
    return b.getvalue()


def from_npy_bytes(b: bytes) -> np.ndarray:
    return np.load(io.BytesIO(b), allow_pickle=False)


def preview_png(vol: np.ndarray, seg: dict | None, z: int) -> bytes:
    import imageio.v3 as iio
    sl = np.clip((vol[z] + 200) / 700.0, 0, 1)        # вікно W700 L150
    rgb = np.stack([sl] * 3, -1)
    if seg is not None:
        for key, col, a in (("blood", (0.9, 0.2, 0.2), 0.35), ("myo", (0.2, 0.8, 0.3), 0.30),
                            ("effusion", (0.2, 0.5, 1.0), 0.45)):
            m = seg[key][z]
            rgb[m] = (1 - a) * rgb[m] + a * np.array(col)
        m = seg["fb"][z]
        rgb[ndi.binary_dilation(m, iterations=2) & ~m] = (1.0, 0.85, 0.0)
    img = (np.kron(rgb, np.ones((3, 3, 1))) * 255).astype(np.uint8)
    return iio.imwrite("<bytes>", img, extension=".png")
