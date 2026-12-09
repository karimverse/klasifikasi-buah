"""Ekstraksi fitur citra buah (HSV, RGB, GLCM, dan LBP) untuk klasifikasi kematangan."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

FEATURE_ORDER: list[str] = [
    "H_cos",
    "H_sin",
    "S_mean",
    "S_std",
    "V_mean",
    "V_std",
    "rasio_gelap",
    "R_mean",
    "G_mean",
    "B_mean",
    "GLCM_contrast",
    "GLCM_dissimilarity",
    "GLCM_homogeneity",
    "GLCM_energy",
    "GLCM_correlation",
    "LBP_0",
    "LBP_1",
    "LBP_2",
    "LBP_3",
    "LBP_4",
    "LBP_5",
    "LBP_6",
    "LBP_7",
    "LBP_8",
    "LBP_9",
]

IMAGE_SIZE: tuple[int, int] = (128, 128)
DARK_VALUE_THRESHOLD: int = 50
GLCM_LEVELS: int = 32
GLCM_DISTANCES: list[int] = [1]
GLCM_ANGLES: list[float] = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
LBP_POINTS: int = 8
LBP_RADIUS: int = 1


@dataclass
class ExtractedArtifacts:
    """Menyimpan DataFrame fitur beserta peta visual pendukung untuk inspeksi."""

    features_df: pd.DataFrame
    resized_rgb: np.ndarray
    dark_mask: np.ndarray
    lbp_map: np.ndarray


def prepare_rgb_image(
    pil_image: Image.Image,
    center_crop_ratio: float = 1.0,
) -> np.ndarray:
    """Konversi PIL Image (dengan koreksi EXIF) menjadi array RGB uint8."""
    oriented = ImageOps.exif_transpose(pil_image).convert("RGB")
    rgb = np.array(oriented, dtype=np.uint8)

    if 0.2 <= center_crop_ratio < 1.0:
        h, w = rgb.shape[:2]
        crop_h = max(1, int(h * center_crop_ratio))
        crop_w = max(1, int(w * center_crop_ratio))
        top = (h - crop_h) // 2
        left = (w - crop_w) // 2
        rgb = rgb[top : top + crop_h, left : left + crop_w]

    return rgb


def extract_features(
    pil_image: Image.Image,
    center_crop_ratio: float = 1.0,
) -> ExtractedArtifacts:
    """Ekstrak 25 fitur warna dan tekstur yang selaras dengan pipeline latih model."""
    rgb = prepare_rgb_image(pil_image, center_crop_ratio=center_crop_ratio)
    resized_rgb = cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2GRAY)

    # Hue di OpenCV berada pada rentang [0, 179] yang merepresentasikan [0, 360) derajat.
    h_rad = hsv[:, :, 0].astype(np.float64) * (2.0 * np.pi / 180.0)
    h_cos = float(np.mean(np.cos(h_rad)))
    h_sin = float(np.mean(np.sin(h_rad)))

    s_channel = hsv[:, :, 1].astype(np.float64)
    v_channel = hsv[:, :, 2].astype(np.float64)
    s_mean = float(np.mean(s_channel))
    s_std = float(np.std(s_channel))
    v_mean = float(np.mean(v_channel))
    v_std = float(np.std(v_channel))

    dark_mask = hsv[:, :, 2] < DARK_VALUE_THRESHOLD
    rasio_gelap = float(np.mean(dark_mask))

    r_mean = float(np.mean(resized_rgb[:, :, 0]))
    g_mean = float(np.mean(resized_rgb[:, :, 1]))
    b_mean = float(np.mean(resized_rgb[:, :, 2]))

    # Kuantisasi intensitas ke 32 level untuk stabilitas fitur tekstur GLCM.
    gray_quantized = (gray.astype(np.int32) * GLCM_LEVELS // 256).astype(np.uint8)
    glcm = graycomatrix(
        gray_quantized,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True,
    )
    glcm_contrast = float(graycoprops(glcm, "contrast").mean())
    glcm_dissimilarity = float(graycoprops(glcm, "dissimilarity").mean())
    glcm_homogeneity = float(graycoprops(glcm, "homogeneity").mean())
    glcm_energy = float(graycoprops(glcm, "energy").mean())
    glcm_correlation = float(graycoprops(glcm, "correlation").mean())

    lbp_map = local_binary_pattern(gray, P=LBP_POINTS, R=LBP_RADIUS, method="uniform")
    lbp_hist, _ = np.histogram(
        lbp_map.ravel(),
        bins=10,
        range=(0, 10),
        density=True,
    )

    values: list[float] = [
        h_cos,
        h_sin,
        s_mean,
        s_std,
        v_mean,
        v_std,
        rasio_gelap,
        r_mean,
        g_mean,
        b_mean,
        glcm_contrast,
        glcm_dissimilarity,
        glcm_homogeneity,
        glcm_energy,
        glcm_correlation,
        *[float(x) for x in lbp_hist],
    ]

    features_df = pd.DataFrame([values], columns=FEATURE_ORDER)
    return ExtractedArtifacts(
        features_df=features_df,
        resized_rgb=resized_rgb,
        dark_mask=dark_mask,
        lbp_map=lbp_map,
    )
