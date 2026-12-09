"""Utilitas pemuatan model SVM Pipeline, inferensi, dan metadata kelas buah."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd

from src.feature_extraction import ExtractedArtifacts, extract_features


@dataclass(frozen=True)
class ClassDisplayInfo:
    """Metadata tampilan dan rekomendasi untuk tiap kelas kematangan."""

    raw_label: str
    fruit_id: str
    fruit_name: str
    fruit_emoji: str
    ripeness_id: str
    ripeness_label: str
    badge_color: str
    badge_bg: str
    summary: str
    recommendation: str


CLASS_METADATA: dict[str, ClassDisplayInfo] = {
    "apple-unripe": ClassDisplayInfo(
        raw_label="apple-unripe",
        fruit_id="apple",
        fruit_name="Apel",
        fruit_emoji="🍏",
        ripeness_id="unripe",
        ripeness_label="Mentah (Unripe)",
        badge_color="#166534",
        badge_bg="#DCFCE7",
        summary="Kulit apel didominasi rona hijau cerah dengan tekstur padat dan minim bercak gelap.",
        recommendation="Simpan pada suhu ruang 3–5 hari atau bersama pisang dalam kantong kertas untuk mempercepat pematangan.",
    ),
    "apple-ripe": ClassDisplayInfo(
        raw_label="apple-ripe",
        fruit_id="apple",
        fruit_name="Apel",
        fruit_emoji="🍎",
        ripeness_id="ripe",
        ripeness_label="Matang Optimal (Ripe)",
        badge_color="#B45309",
        badge_bg="#FEF3C7",
        summary="Warna merah/merah-kuning merata dengan tingkat kecerahan seimbang dan permukaan halus.",
        recommendation="Siap dikonsumsi langsung! Simpan di laci kulkas (crisper) agar tetap renyah hingga 2–3 minggu.",
    ),
    "apple-overripe": ClassDisplayInfo(
        raw_label="apple-overripe",
        fruit_id="apple",
        fruit_name="Apel",
        fruit_emoji="🍎",
        ripeness_id="overripe",
        ripeness_label="Terlalu Matang (Overripe)",
        badge_color="#9F1239",
        badge_bg="#FFE4E6",
        summary="Terdeteksi penurunan kecerahan, peningkatan rasio area gelap/kecokelatan, dan tekstur lebih kasar.",
        recommendation="Sebaiknya segera diolah menjadi selai, jus, saus apel, atau kue; pisahkan bagian yang memar.",
    ),
    "banana-unripe": ClassDisplayInfo(
        raw_label="banana-unripe",
        fruit_id="banana",
        fruit_name="Pisang",
        fruit_emoji="🍌",
        ripeness_id="unripe",
        ripeness_label="Mentah (Unripe)",
        badge_color="#166534",
        badge_bg="#DCFCE7",
        summary="Dominasi warna hijau dengan saturasi seragam menandakan kandungan pati masih tinggi.",
        recommendation="Biarkan pada suhu ruang yang sejuk dan berventilasi 2–4 hari hingga kulit berubah kuning.",
    ),
    "banana-ripe": ClassDisplayInfo(
        raw_label="banana-ripe",
        fruit_id="banana",
        fruit_name="Pisang",
        fruit_emoji="🍌",
        ripeness_id="ripe",
        ripeness_label="Matang Optimal (Ripe)",
        badge_color="#B45309",
        badge_bg="#FEF3C7",
        summary="Warna kuning cerah merata dengan nilai kecerahan tinggi dan hampir tanpa bercak hitam.",
        recommendation="Kondisi terbaik untuk dimakan langsung, smoothie, atau topping sarapan. Konsumsi dalam 1–3 hari.",
    ),
    "banana-overripe": ClassDisplayInfo(
        raw_label="banana-overripe",
        fruit_id="banana",
        fruit_name="Pisang",
        fruit_emoji="🍌",
        ripeness_id="overripe",
        ripeness_label="Terlalu Matang (Overripe)",
        badge_color="#9F1239",
        badge_bg="#FFE4E6",
        summary="Peningkatan kontras tekstur dan bercak gelap/kecokelatan pada kulit pisang.",
        recommendation="Sangat manis dan cocok untuk pisang goreng, bolu pisang (banana bread), pancake, atau dibekukan.",
    ),
    "mango-unripe": ClassDisplayInfo(
        raw_label="mango-unripe",
        fruit_id="mango",
        fruit_name="Mangga",
        fruit_emoji="🥭",
        ripeness_id="unripe",
        ripeness_label="Mentah (Unripe)",
        badge_color="#166534",
        badge_bg="#DCFCE7",
        summary="Kulit mangga masih hijau segar dengan rona kekuningan yang rendah.",
        recommendation="Simpan di suhu ruang 3–6 hari hingga aroma manis muncul dan kulit mulai menguning/memerah.",
    ),
    "mango-ripe": ClassDisplayInfo(
        raw_label="mango-ripe",
        fruit_id="mango",
        fruit_name="Mangga",
        fruit_emoji="🥭",
        ripeness_id="ripe",
        ripeness_label="Matang Optimal (Ripe)",
        badge_color="#B45309",
        badge_bg="#FEF3C7",
        summary="Perpaduan warna kuning-oranye hingga kemerahan yang cerah dengan tekstur kulit halus.",
        recommendation="Siap dinikmati segar atau sebagai jus/puding. Simpan di kulkas jika ingin menunda konsumsi 2–4 hari.",
    ),
    "mango-overripe": ClassDisplayInfo(
        raw_label="mango-overripe",
        fruit_id="mango",
        fruit_name="Mangga",
        fruit_emoji="🥭",
        ripeness_id="overripe",
        ripeness_label="Terlalu Matang (Overripe)",
        badge_color="#9F1239",
        badge_bg="#FFE4E6",
        summary="Kulit menunjukkan penggelapan warna dan variasi tekstur permukaan yang lebih tinggi.",
        recommendation="Segera periksa daging buah; gunakan bagian yang masih baik untuk jus, sorbet, atau selai mangga.",
    ),
}


@dataclass
class PredictionResult:
    """Hasil lengkap inferensi model SVM beserta skor tiap kelas dan proyeksi PCA."""

    predicted_label: str
    display_info: ClassDisplayInfo
    relative_confidence: float
    scores_df: pd.DataFrame
    pca_components: np.ndarray
    artifacts: ExtractedArtifacts


def _softmax(values: np.ndarray) -> np.ndarray:
    """Konversi skor keputusan OvR menjadi bobot relatif yang ter-normalisasi."""
    shifted = values - np.max(values)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


def load_model_bundle(models_dir: Path) -> tuple[Any, dict[str, Any]]:
    """Muat pipeline SVM dan metadata JSON dari direktori model."""
    model_path = models_dir / "model_svm.pkl"
    metadata_path = models_dir / "metadata.json"

    model = joblib.load(model_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return model, metadata


def predict_image(
    model: Any,
    pil_image: Any,
    center_crop_ratio: float = 1.0,
) -> PredictionResult:
    """Jalankan ekstraksi 25 fitur dan prediksi kematangan buah menggunakan model SVM."""
    artifacts = extract_features(pil_image, center_crop_ratio=center_crop_ratio)
    features_df = artifacts.features_df

    predicted_label = str(model.predict(features_df)[0])
    decision_scores = np.asarray(model.decision_function(features_df)[0], dtype=np.float64)
    rel_weights = _softmax(decision_scores)

    # Hitung proyeksi PCA untuk transparansi fitur di panel analisis teknis.
    scaler_step = model.named_steps["standardscaler"]
    pca_step = model.named_steps["pca"]
    scaled_features = scaler_step.transform(features_df)
    pca_components = pca_step.transform(scaled_features)[0]

    classes = [str(c) for c in model.classes_]
    rows = []
    for cls_name, raw_score, rel_weight in zip(classes, decision_scores, rel_weights):
        info = CLASS_METADATA[cls_name]
        rows.append(
            {
                "Kelas": cls_name,
                "Buah": f"{info.fruit_emoji} {info.fruit_name}",
                "Tingkat Kematangan": info.ripeness_label,
                "Skor SVM": float(raw_score),
                "Skor Relatif (%)": float(rel_weight * 100.0),
            }
        )

    scores_df = (
        pd.DataFrame(rows)
        .sort_values(by=["Skor SVM", "Skor Relatif (%)"], ascending=False)
        .reset_index(drop=True)
    )

    display_info = CLASS_METADATA[predicted_label]
    winner_weight = float(rel_weights[classes.index(predicted_label)] * 100.0)

    return PredictionResult(
        predicted_label=predicted_label,
        display_info=display_info,
        relative_confidence=winner_weight,
        scores_df=scores_df,
        pca_components=pca_components,
        artifacts=artifacts,
    )
