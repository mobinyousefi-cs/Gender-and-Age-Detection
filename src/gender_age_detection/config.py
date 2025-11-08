#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Gender and Age Detection with OpenCV
File: config.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Central configuration module for the gender_age_detection package.
Defines paths to model files, label constants (age buckets, gender labels),
preprocessing parameters, and small utilities such as ensure_models_dir().

Usage:
from gender_age_detection.config import MODELS_DIR, AGE_BUCKETS, GENDER_LABELS

Notes:
- Model paths assume that pre-trained Caffe models live under:
  src/gender_age_detection/models/
- Update paths here if you restructure the project.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final, List

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PACKAGE_ROOT: Final[Path] = Path(__file__).resolve().parent
PROJECT_ROOT: Final[Path] = PACKAGE_ROOT.parent.parent

# Directory where all model files are expected to live.
MODELS_DIR: Final[Path] = PACKAGE_ROOT / "models"

# Face detector (OpenCV DNN, ResNet10 SSD)
FACE_PROTO: Final[Path] = MODELS_DIR / "deploy.prototxt"
FACE_MODEL: Final[Path] = MODELS_DIR / "res10_300x300_ssd_iter_140000.caffemodel"

# Age & gender classification (Tal Hassner & Gil Levi models on Adience)
AGE_PROTO: Final[Path] = MODELS_DIR / "age_deploy.prototxt"
AGE_MODEL: Final[Path] = MODELS_DIR / "age_net.caffemodel"

GENDER_PROTO: Final[Path] = MODELS_DIR / "gender_deploy.prototxt"
GENDER_MODEL: Final[Path] = MODELS_DIR / "gender_net.caffemodel"

# ---------------------------------------------------------------------------
# Labels & preprocessing
# ---------------------------------------------------------------------------

# Age buckets as defined by the Adience benchmark / original model
AGE_BUCKETS: Final[List[str]] = [
    "(0-2)",
    "(4-6)",
    "(8-12)",
    "(15-20)",
    "(25-32)",
    "(38-43)",
    "(48-53)",
    "(60-100)",
]

GENDER_LABELS: Final[List[str]] = ["Male", "Female"]

# Mean values used to normalize the CNN input blobs
# These are standard for the original age/gender networks (BGR channels).
MODEL_MEAN_VALUES: Final[tuple[float, float, float]] = (
    78.4263377603,
    87.7689143744,
    114.895847746,
)

# Default confidence threshold for face detection
DEFAULT_CONFIDENCE_THRESHOLD: Final[float] = 0.7


def ensure_models_dir() -> Path:
    """Ensure that the models directory exists (create it if missing).

    Returns
    -------
    Path
        The resolved path to the models directory.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return MODELS_DIR
