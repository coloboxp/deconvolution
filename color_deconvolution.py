"""Color deconvolution combining robustness and usability."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Sequence, Tuple, Union

import numpy as np

try:
    from PIL import Image
    _HAS_PIL = True
except Exception:  # pragma: no cover - PIL is optional
    _HAS_PIL = False

RGBLike = Union[Sequence[float], Sequence[int], np.ndarray]
ImageLike = Union[np.ndarray, "Image.Image"]


def _to_float_rgb(image: ImageLike) -> Tuple[np.ndarray, np.dtype, bool]:
    """Return (array in 0..1 float32, original dtype, was_uint8_scaled flag)."""
    if _HAS_PIL and isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB"))
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError("Expected an RGB image with shape (H, W, 3).")
    orig_dtype = arr.dtype
    if np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32) / 255.0
        return arr, orig_dtype, True
    arr = arr.astype(np.float32)
    return arr, orig_dtype, False


def _from_float_rgb(arr01: np.ndarray, orig_dtype: np.dtype, scaled_from_uint8: bool) -> np.ndarray:
    arr01 = np.clip(arr01, 0.0, 1.0)
    if scaled_from_uint8:
        return (arr01 * 255.0 + 0.5).astype(np.uint8)
    return arr01.astype(orig_dtype)


def _as_color_vector(color: RGBLike) -> np.ndarray:
    arr = np.asarray(color, dtype=np.float32).reshape(3)
    if arr.max() > 1.0:
        arr = arr / 255.0
    return arr


def _normalize_component(values: np.ndarray, eps: float) -> np.ndarray:
    max_abs = np.max(np.abs(values))
    if max_abs <= eps:
        return np.zeros_like(values, dtype=np.float32)
    return values * (255.0 / max_abs)


@dataclass
class ColorTriplets:
    paper: np.ndarray
    undesired: np.ndarray
    desired: np.ndarray

    def to_dict(self, scale: float = 255.0) -> Dict[str, Tuple[float, float, float]]:
        return {
            "paper": tuple((self.paper * scale).tolist()),
            "undesired": tuple((self.undesired * scale).tolist()),
            "desired": tuple((self.desired * scale).tolist()),
        }


class ColorDeconvolution:
    """Color deconvolution with cached basis and flexible I/O."""

    def __init__(
        self,
        paper: Optional[RGBLike] = None,
        undesired: Optional[RGBLike] = None,
        desired: Optional[RGBLike] = None,
        eps: float = 1e-8,
    ) -> None:
        self.eps = eps
        self._triplets: Optional[ColorTriplets] = None
        self._paper: Optional[np.ndarray] = None
        self._basis: Optional[np.ndarray] = None
        self._basis_inv: Optional[np.ndarray] = None
        if paper is not None or undesired is not None or desired is not None:
            if paper is None or undesired is None or desired is None:
                raise ValueError("Provide paper, undesired, and desired colors together.")
            self.set_colors(paper, undesired, desired)

    # ------------------------------------------------------------------
    # Color setup

    @property
    def colors(self) -> Optional[Dict[str, Tuple[float, float, float]]]:
        if self._triplets is None:
            return None
        return self._triplets.to_dict()

    def set_colors(self, paper: RGBLike, undesired: RGBLike, desired: RGBLike) -> None:
        p = _as_color_vector(paper)
        u = _as_color_vector(undesired)
        d = _as_color_vector(desired)

        u_vec = u - p
        d_vec = d - p
        u_norm = np.linalg.norm(u_vec)
        d_norm = np.linalg.norm(d_vec)
        if u_norm < self.eps or d_norm < self.eps:
            raise ValueError("Reference colors must be distinct from paper.")
        u_vec /= u_norm
        d_vec /= d_norm

        n_vec = np.cross(u_vec, d_vec)
        n_norm = np.linalg.norm(n_vec)
        if n_norm < self.eps:
            raise ValueError("Undesired and desired colors are nearly colinear.")
        n_vec /= n_norm

        self._paper = p.astype(np.float32)
        self._basis = np.stack([u_vec, d_vec, n_vec], axis=1).astype(np.float32)
        self._basis_inv = np.linalg.inv(self._basis).astype(np.float32)
        self._triplets = ColorTriplets(paper=self._paper, undesired=u, desired=d)

    def set_colors_from_image(
        self,
        image: ImageLike,
        paper_pos: Tuple[int, int],
        undesired_pos: Tuple[int, int],
        desired_pos: Tuple[int, int],
        sample_size: int = 1,
    ) -> None:
        if sample_size < 1:
            raise ValueError("sample_size must be >= 1")
        paper = self.sample_color(image, paper_pos, sample_size)
        undesired = self.sample_color(image, undesired_pos, sample_size)
        desired = self.sample_color(image, desired_pos, sample_size)
        self.set_colors(paper, undesired, desired)

    @staticmethod
    def sample_color(image: ImageLike, position: Tuple[int, int], sample_size: int = 1) -> Tuple[float, float, float]:
        if sample_size < 1:
            raise ValueError("sample_size must be >= 1")
        arr, _, scaled = _to_float_rgb(image)
        row, col = position
        h, w, _ = arr.shape
        half = sample_size // 2
        r0 = max(0, row - half)
        r1 = min(h, row + half + 1)
        c0 = max(0, col - half)
        c1 = min(w, col + half + 1)
        patch = arr[r0:r1, c0:c1, :]
        mean = patch.mean(axis=(0, 1))
        if scaled:
            mean = mean * 255.0
        return tuple(mean.tolist())

    # ------------------------------------------------------------------
    # Core transforms

    def _ensure_ready(self) -> None:
        if self._paper is None or self._basis is None or self._basis_inv is None:
            raise ValueError("Reference colors not set. Call set_colors first.")

    def _coefficients(self, arr01: np.ndarray) -> np.ndarray:
        self._ensure_ready()
        h, w, _ = arr01.shape
        flat = arr01.reshape(-1, 3)
        rhs = flat - self._paper[None, :]
        coeffs = rhs @ self._basis_inv.T
        return coeffs.reshape(h, w, 3)

    def _reconstruct(self, coeffs: np.ndarray) -> np.ndarray:
        self._ensure_ready()
        h, w, _ = coeffs.shape
        flat = coeffs.reshape(-1, 3)
        rgb = (flat @ self._basis.T) + self._paper[None, :]
        return rgb.reshape(h, w, 3)

    # ------------------------------------------------------------------
    # Public API

    def decompose_color(self, color: RGBLike) -> Dict[str, float]:
        self._ensure_ready()
        vec = _as_color_vector(color)
        coeff = self._basis_inv @ (vec - self._paper)
        return {"u": float(coeff[0]), "d": float(coeff[1]), "n": float(coeff[2])}

    def remove(self, image: ImageLike, remove: Literal["undesired", "desired"] = "undesired") -> np.ndarray:
        arr01, orig_dtype, scaled = _to_float_rgb(image)
        coeffs = self._coefficients(arr01)
        if remove == "undesired":
            coeffs[..., 0] = 0.0
        elif remove == "desired":
            coeffs[..., 1] = 0.0
        else:
            raise ValueError("remove must be 'undesired' or 'desired'")
        out = self._reconstruct(coeffs)
        return _from_float_rgb(out, orig_dtype, scaled)

    def remove_undesired(self, image: ImageLike) -> np.ndarray:
        return self.remove(image, remove="undesired")

    def remove_desired(self, image: ImageLike) -> np.ndarray:
        return self.remove(image, remove="desired")

    def components(self, image: ImageLike) -> Tuple[np.ndarray, np.ndarray]:
        arr01, _, _ = _to_float_rgb(image)
        coeffs = self._coefficients(arr01)
        return coeffs[..., 0], coeffs[..., 1]

    def component_image(self, image: ImageLike, component: Literal["u", "d", "both"] = "both") -> np.ndarray:
        arr01, _, _ = _to_float_rgb(image)
        coeffs = self._coefficients(arr01)
        h, w = coeffs.shape[:2]
        if component == "u":
            norm = _normalize_component(coeffs[..., 0], self.eps)
            return np.clip(norm, 0, 255).astype(np.uint8).reshape(h, w)
        if component == "d":
            norm = _normalize_component(coeffs[..., 1], self.eps)
            return np.clip(norm, 0, 255).astype(np.uint8).reshape(h, w)
        if component != "both":
            raise ValueError("component must be 'u', 'd', or 'both'")

        u_norm = np.clip(_normalize_component(coeffs[..., 0], self.eps), 0, 255).astype(np.uint8).reshape(h, w)
        d_norm = np.clip(_normalize_component(coeffs[..., 1], self.eps), 0, 255).astype(np.uint8).reshape(h, w)
        result = np.zeros((h, w, 3), dtype=np.uint8)
        result[..., 0] = u_norm
        result[..., 1] = d_norm
        result[..., 2] = np.maximum(u_norm, d_norm)
        return result

    def pseudocolor(self, image: ImageLike, rescale: bool = True) -> np.ndarray:
        arr01, orig_dtype, scaled = _to_float_rgb(image)
        u_map, d_map = self.components(arr01)
        u_map = np.maximum(u_map, 0.0)
        d_map = np.maximum(d_map, 0.0)
        vis = np.stack([u_map, d_map, np.zeros_like(u_map)], axis=-1)
        if rescale:
            for c in range(2):
                mx = np.percentile(vis[..., c], 99.0)
                if mx > self.eps:
                    vis[..., c] /= mx
        vis = np.clip(vis, 0.0, 1.0)
        return _from_float_rgb(vis, orig_dtype, scaled)

    def export_colors(self, scale: float = 255.0) -> Dict[str, Tuple[float, float, float]]:
        if self._triplets is None:
            raise ValueError("Reference colors not set.")
        return self._triplets.to_dict(scale=scale)


def deconvolve_colors(
    image: ImageLike,
    paper_color: RGBLike,
    undesired_color: RGBLike,
    desired_color: RGBLike,
    remove: Literal["undesired", "desired"] = "undesired",
) -> np.ndarray:
    cd = ColorDeconvolution(paper_color, undesired_color, desired_color)
    return cd.remove(image, remove=remove)


__all__ = [
    "ColorDeconvolution",
    "ColorTriplets",
    "deconvolve_colors",
]
