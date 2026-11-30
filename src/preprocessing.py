"""OpenCV image preprocessing utilities for maritime container inspection.

Provides:
- Aspect-ratio-preserving letterbox resize
- BIC code crop preparation (grayscale, CLAHE contrast enhancement, sharpening,
  deskewing/tilt correction, adaptive thresholding)
- HSV rust pixel segmentation and visual texture feature extraction for
  damage severity regression
"""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np


def letterbox_resize(
    image: np.ndarray,
    target_size: Tuple[int, int] = (640, 640),
    pad_color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Resize image to target_size while preserving aspect ratio via letterboxing.

    Returns:
        Tuple of (padded_image, scale_ratio, (pad_left, pad_top)).
    """
    if image is None or image.size == 0:
        raise ValueError("Input image is empty or None.")

    h, w = image.shape[:2]
    target_w, target_h = target_size
    scale = min(target_w / w, target_h / h)

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = target_w - new_w
    pad_h = target_h - new_h
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    bordered = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=pad_color,
    )
    return bordered, scale, (pad_left, pad_top)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR or RGB image to single-channel grayscale."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty or None.")
    if image.ndim == 2:
        return image.copy()
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_clahe(
    gray_image: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)."""
    gray = to_grayscale(gray_image) if gray_image.ndim != 2 else gray_image
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def sharpen_image(image: np.ndarray, strength: float = 1.5) -> np.ndarray:
    """Sharpen image using unsharp masking to clarify faded container stencils."""
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=1.2)
    sharpened = cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def deskew_image(
    gray_image: np.ndarray,
    max_angle: float = 15.0,
) -> Tuple[np.ndarray, float]:
    """Estimate and correct mild skew angle in cropped BIC code regions.

    Uses minimum-area bounding rectangle of foreground text pixels. Only rotates
    when the detected angle is within ``[-max_angle, max_angle]`` degrees and
    non-trivial (> 0.5 deg).

    Returns:
        Tuple of (deskewed_image, applied_angle_degrees).
    """
    gray = to_grayscale(gray_image) if gray_image.ndim != 2 else gray_image
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Ensure text pixels are white for coordinate extraction
    if np.mean(binary) > 127:
        binary = cv2.bitwise_not(binary)

    coords = np.column_stack(np.where(binary > 0))
    if len(coords) < 20:
        return gray.copy(), 0.0

    # OpenCV minAreaRect expects (x, y)
    points = coords[:, ::-1].astype(np.float32)
    rect = cv2.minAreaRect(points)
    angle = rect[-1]

    if angle < -45.0:
        angle = 90.0 + angle
    elif angle > 45.0:
        angle = angle - 90.0

    if abs(angle) < 0.5 or abs(angle) > max_angle:
        return gray.copy(), 0.0

    h, w = gray.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        gray,
        rot_mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, float(angle)


def preprocess_bic_crop(
    crop_bgr: np.ndarray,
    clahe_clip_limit: float = 2.5,
    clahe_tile_grid_size: Tuple[int, int] = (8, 8),
    upscale_min_height: int = 80,
    return_binary: bool = False,
) -> Dict[str, np.ndarray | float]:
    """Full OpenCV preprocessing pipeline for a cropped BIC code region.

    Steps:
    1. Upscale tiny crops so OCR characters have sufficient pixel height.
    2. Convert to grayscale.
    3. Enhance contrast with CLAHE (handles maritime glare & shadows).
    4. Denoise lightly while preserving edges (bilateral filter).
    5. Sharpen stenciled characters.
    6. Deskew mild rotation.
    7. Optionally compute adaptive thresholded binary image.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        raise ValueError("BIC crop image is empty or None.")

    img = crop_bgr.copy()
    h, w = img.shape[:2]
    if h < upscale_min_height and h > 0:
        scale = upscale_min_height / float(h)
        img = cv2.resize(
            img,
            (max(1, int(round(w * scale))), upscale_min_height),
            interpolation=cv2.INTER_CUBIC,
        )

    gray = to_grayscale(img)
    clahe_img = apply_clahe(gray, clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid_size)
    denoised = cv2.bilateralFilter(clahe_img, d=5, sigmaColor=50, sigmaSpace=50)
    sharpened = sharpen_image(denoised, strength=1.2)
    deskewed, angle = deskew_image(sharpened)

    result: Dict[str, np.ndarray | float] = {
        "gray": gray,
        "clahe": clahe_img,
        "sharpened": sharpened,
        "processed": deskewed,
        "skew_angle": angle,
    }

    if return_binary:
        binary = cv2.adaptiveThreshold(
            deskewed,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=15,
            C=5,
        )
        result["binary"] = binary

    return result


def compute_hsv_rust_features(image_bgr: np.ndarray) -> Dict[str, float]:
    """Extract HSV rust pixel ratio and surface roughness/texture features.

    Rust on maritime containers predominantly occupies reddish-orange to brown
    hues in OpenCV HSV space:
    - Hue in [0, 22] or [168, 179]
    - Saturation >= 55
    - Value in [35, 220]

    Also computes Laplacian variance (surface roughness / flaking) and edge
    density via Canny to enrich the severity regression feature vector.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {
            "hsv_rust_ratio": 0.0,
            "hsv_rust_mean_sat": 0.0,
            "hsv_rust_mean_val": 0.0,
            "texture_edge_density": 0.0,
            "texture_roughness": 0.0,
        }

    if image_bgr.ndim == 2:
        bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    else:
        bgr = image_bgr

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Low-hue orange/brown/red rust + high-hue dark red rust
    lower_rust_1 = np.array([0, 55, 35], dtype=np.uint8)
    upper_rust_1 = np.array([22, 255, 220], dtype=np.uint8)
    lower_rust_2 = np.array([168, 55, 35], dtype=np.uint8)
    upper_rust_2 = np.array([179, 255, 220], dtype=np.uint8)

    mask1 = cv2.inRange(hsv, lower_rust_1, upper_rust_1)
    mask2 = cv2.inRange(hsv, lower_rust_2, upper_rust_2)
    rust_mask = cv2.bitwise_or(mask1, mask2)

    total_pixels = float(rust_mask.size)
    rust_pixels = float(np.count_nonzero(rust_mask))
    rust_ratio = rust_pixels / total_pixels if total_pixels > 0 else 0.0

    if rust_pixels > 0:
        rust_sat = float(np.mean(hsv[:, :, 1][rust_mask > 0])) / 255.0
        rust_val = float(np.mean(hsv[:, :, 2][rust_mask > 0])) / 255.0
    else:
        rust_sat = 0.0
        rust_val = 0.0

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 180)
    edge_density = float(np.count_nonzero(edges)) / total_pixels if total_pixels > 0 else 0.0
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Normalize roughness smoothly to [0, 1]
    roughness_norm = float(np.tanh(laplacian_var / 1500.0))

    return {
        "hsv_rust_ratio": round(rust_ratio, 6),
        "hsv_rust_mean_sat": round(rust_sat, 6),
        "hsv_rust_mean_val": round(rust_val, 6),
        "texture_edge_density": round(edge_density, 6),
        "texture_roughness": round(roughness_norm, 6),
    }


def crop_region(
    image: np.ndarray,
    bbox_xyxy: Tuple[float, float, float, float],
    padding_ratio: float = 0.05,
) -> np.ndarray:
    """Safely crop a bounding box [x1, y1, x2, y2] with optional relative padding."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    pad_x = bw * padding_ratio
    pad_y = bh * padding_ratio

    ix1 = max(0, int(np.floor(x1 - pad_x)))
    iy1 = max(0, int(np.floor(y1 - pad_y)))
    ix2 = min(w, int(np.ceil(x2 + pad_x)))
    iy2 = min(h, int(np.ceil(y2 + pad_y)))

    if ix2 <= ix1 or iy2 <= iy1:
        return image.copy()
    return image[iy1:iy2, ix1:ix2].copy()

