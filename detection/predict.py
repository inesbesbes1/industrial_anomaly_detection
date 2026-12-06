
"""
Fonction d'inférence PatchCore.

Utilisation :
    from detection.predict import predict

    result = predict(image, category="bottle", model_source="external")

Sources :
    external : external_models/<category>/patchcore_<category>.ckpt
    mvtec    : models/patchcore_<category>.ckpt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .common import checkpoint_path, load_config, normalize, quiet, resolve


# Cache des modèles déjà chargés
_CACHE: dict[str, Any] = {}


VALID_CATEGORIES = {
    "bottle",
    "cable",
    "leather",
    "transistor",
}


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def get_model(
    category: str,
    config: str | Path | None = None,
    model_source: str = "external",
):
    """
    Charge une seule fois le modèle PatchCore correspondant
    à la catégorie et à la source sélectionnée.
    """

    if category not in VALID_CATEGORIES:
        raise ValueError(f"Catégorie inconnue : {category}")

    if model_source not in ("external", "mvtec"):
        raise ValueError(
            "model_source doit être 'external' ou 'mvtec'."
        )

    cfg = load_config(config)

    if model_source == "external":
        ckpt = resolve(
            Path("external_models")
            / category
            / f"patchcore_{category}.ckpt"
        )
    else:
        ckpt = checkpoint_path(cfg, category)

    key = str(ckpt.resolve())

    if key not in _CACHE:
        from anomalib.models import Patchcore

        quiet()

        if not ckpt.exists():
            raise FileNotFoundError(
                f"Checkpoint introuvable : {ckpt}"
            )

        dev = _device()

        model = Patchcore.load_from_checkpoint(
            str(ckpt),
            map_location=dev,
        ).to(dev)

        model.eval()

        # On récupère les scores bruts pour appliquer
        # notre propre normalisation.
        model.post_processor.enable_normalization = False

        _CACHE[key] = (model, cfg, dev)

    return _CACHE[key]


def _to_rgb(image) -> np.ndarray:
    """
    Accepte :
    - un chemin vers une image ;
    - une image PIL ;
    - un tableau NumPy RGB ou RGBA.

    Utilise imdecode pour prendre en charge les chemins
    Windows contenant des caractères accentués.
    """

    if isinstance(image, (str, Path)):
        image_path = Path(image)

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        image_bytes = np.fromfile(
            str(image_path),
            dtype=np.uint8,
        )

        bgr = cv2.imdecode(
            image_bytes,
            cv2.IMREAD_COLOR,
        )

        if bgr is None:
            raise ValueError(
                f"Impossible de décoder l'image : {image_path}"
            )

        return cv2.cvtColor(
            bgr,
            cv2.COLOR_BGR2RGB,
        )

    # PIL ou tableau NumPy
    if hasattr(image, "convert") and not isinstance(image, np.ndarray):
        image = image.convert("RGB")
        arr = np.asarray(image)
    else:
        arr = np.asarray(image)

    if arr.ndim == 2:
        arr = cv2.cvtColor(
            arr,
            cv2.COLOR_GRAY2RGB,
        )

    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ValueError(
            "Image invalide : format RGB ou RGBA attendu."
        )

    if arr.shape[-1] == 4:
        arr = arr[..., :3]

    if arr.dtype != np.uint8:
        if arr.max() <= 1.0:
            arr = arr * 255

        arr = np.clip(
            arr,
            0,
            255,
        ).astype(np.uint8)

    return arr


def _map_to_original(
    amap: np.ndarray,
    cfg: dict,
    h: int,
    w: int,
) -> np.ndarray:
    """
    Remet la carte d'anomalie à la taille de l'image originale.
    """

    size = tuple(
        cfg["model"].get(
            "image_size",
            (256, 256),
        )
    )

    crop = cfg["model"].get("center_crop")

    if crop:
        full = np.zeros(
            size,
            dtype=np.float32,
        )

        y0 = (size[0] - crop[0]) // 2
        x0 = (size[1] - crop[1]) // 2

        full[
            y0:y0 + crop[0],
            x0:x0 + crop[1],
        ] = cv2.resize(
            amap,
            (crop[1], crop[0]),
        )

        amap = full

    return cv2.resize(
        amap,
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )


def predict(
    image,
    category: str,
    config: str | Path | None = None,
    model_source: str = "external",
) -> dict:
    """
    Analyse une image avec PatchCore.

    Retourne :
        category
        status
        anomaly_score
        threshold
        anomaly_map
        pixel_threshold
        raw_score
        raw_threshold
        image_size
        inference_time_ms
        in_domain
        domain_score
        domain_threshold
        model_source
    """

    import torch
    import torch.nn.functional as F

    model, cfg, dev = get_model(
        category,
        config,
        model_source,
    )

    rgb = _to_rgb(image)
    h, w = rgb.shape[:2]

    # Conversion RGB vers tenseur PyTorch
    x = (
        torch.from_numpy(rgb)
        .permute(2, 0, 1)
        .float()
        .div(255.0)
        .unsqueeze(0)
        .to(dev)
    )

    size = tuple(
        cfg["model"].get(
            "image_size",
            (256, 256),
        )
    )

    # Même redimensionnement que le preprocessing d'évaluation
    x = F.interpolate(
        x,
        size=size,
        mode="bilinear",
        antialias=True,
        align_corners=False,
    )

    # Inférence
    t0 = time.perf_counter()

    with torch.no_grad():
        out = model(x)

    inference_time = (
        time.perf_counter() - t0
    ) * 1000

    pp = model.post_processor

    # Scores et carte bruts
    raw_score = float(
        out.pred_score.reshape(-1)[0]
    )

    raw_map = (
        out.anomaly_map
        .detach()
        .cpu()
        .float()
        .numpy()
        .reshape(out.anomaly_map.shape[-2:])
    )

    # Seuils appris par Anomalib : valeurs par défaut pour toutes les sources.
    # MVTec conserve toujours les seuils enregistrés dans son checkpoint.
    img_thr = float(pp.image_threshold)
    pix_thr = float(pp.pixel_threshold)

    # Seuil image indépendant pour les modèles entraînés sur le dataset externe.
    # Exemple config.yaml : external_thresholds.image.bottle = 54.3015
    if model_source == "external":
        external_thresholds = cfg.get("external_thresholds", {}) or {}
        external_image_thresholds = (
            external_thresholds.get("image", {}) or {}
        )
        img_thr = float(
            external_image_thresholds.get(category, img_thr)
        )

    # Normalisation des scores
    score = normalize(
        raw_score,
        float(pp.image_min),
        float(pp.image_max),
        img_thr,
    )

    amap = normalize(
        raw_map,
        float(pp.pixel_min),
        float(pp.pixel_max),
        pix_thr,
    )

    # Retour à la résolution originale
    amap = _map_to_original(
        amap,
        cfg,
        h,
        w,
    )

    # Contrôle hors domaine
    domain_score = (
        float(np.median(raw_map) / pix_thr)
        if pix_thr
        else 0.0
    )

    domain_cfg = cfg.get("domain_check", {}) or {}

    if model_source == "external":
        # Contrôle de domaine indépendant pour les modèles externes.
        # Exemple config.yaml : external_thresholds.domain.bottle = 1.5
        external_thresholds = cfg.get("external_thresholds", {}) or {}
        external_domain_thresholds = (
            external_thresholds.get("domain", {}) or {}
        )

        # Compatibilité avec l'ancien domain_check.external_threshold
        # si aucune valeur spécifique à la catégorie n'est définie.
        fallback_domain_thr = domain_cfg.get("external_threshold", 1.0)
        domain_thr = float(
            external_domain_thresholds.get(
                category,
                fallback_domain_thr,
            )
        )
    else:
        # MVTec : logique originale inchangée.
        domain_thr = float(
            (domain_cfg.get("per_category") or {}).get(
                category,
                domain_cfg.get("threshold", 1.0),
            )
        )

    return {
        "category": category,

        "status": (
            "anomalous"
            if raw_score >= img_thr
            else "normal"
        ),

        "anomaly_score": round(
            float(score),
            4,
        ),

        "threshold": 0.5,

        "anomaly_map": amap.astype(
            np.float32
        ),

        "pixel_threshold": 0.5,

        "raw_score": round(
            raw_score,
            4,
        ),

        "raw_threshold": round(
            img_thr,
            4,
        ),

        "image_size": [
            h,
            w,
        ],

        "inference_time_ms": round(
            inference_time,
            1,
        ),

        "in_domain": (
            domain_score <= domain_thr
        ),

        "domain_score": round(
            domain_score,
            4,
        ),

        "domain_threshold": domain_thr,

        "model_source": model_source,
    }


def to_json(result: dict) -> dict:
    """Retire la carte pour rendre le résultat sérialisable en JSON."""

    return {
        key: value
        for key, value in result.items()
        if key != "anomaly_map"
    }


def main() -> None:
    from .visualize import (
        draw_contours,
        overlay_heatmap,
    )

    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    ap.add_argument(
        "--image",
        required=True,
    )

    ap.add_argument(
        "--category",
        required=True,
        choices=sorted(VALID_CATEGORIES),
    )

    ap.add_argument(
        "--config",
        default=None,
    )

    ap.add_argument(
        "--source",
        choices=["external", "mvtec"],
        default="external",
    )

    ap.add_argument(
        "--out",
        default=None,
    )

    args = ap.parse_args()

    result = predict(
        args.image,
        args.category,
        args.config,
        model_source=args.source,
    )

    print(
        json.dumps(
            to_json(result),
            indent=2,
            ensure_ascii=False,
        )
    )

    if args.out:
        rgb = _to_rgb(args.image)

        vis = draw_contours(
            overlay_heatmap(
                rgb,
                result["anomaly_map"],
            ),
            result["anomaly_map"] >= 0.5,
            (255, 255, 255),
        )

        # Écriture compatible avec les chemins Unicode
        output_path = Path(args.out)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        extension = output_path.suffix or ".png"

        success, encoded = cv2.imencode(
            extension,
            cv2.cvtColor(
                vis,
                cv2.COLOR_RGB2BGR,
            ),
        )

        if not success:
            raise ValueError(
                f"Impossible d'encoder l'image : {output_path}"
            )

        encoded.tofile(str(output_path))

        print(
            f"Superposition enregistrée : {output_path}"
        )


if __name__ == "__main__":
    main()
