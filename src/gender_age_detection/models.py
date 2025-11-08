#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Gender and Age Detection with OpenCV
File: models.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Model loading utilities for the gender_age_detection package. Encapsulates
all OpenCV DNN / Caffe loading logic for the face detector and the
age/gender classification networks.

Usage:
from gender_age_detection.models import load_all_models

face_net, age_net, gender_net = load_all_models()

Notes:
- Raises ModelLoadError with a clear message if any required model file is missing.
- Expects the following files in src/gender_age_detection/models/:
  - deploy.prototxt
  - res10_300x300_ssd_iter_140000.caffemodel
  - age_deploy.prototxt
  - age_net.caffemodel
  - gender_deploy.prototxt
  - gender_net.caffemodel
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2

from .config import (
    AGE_MODEL,
    AGE_PROTO,
    FACE_MODEL,
    FACE_PROTO,
    GENDER_MODEL,
    GENDER_PROTO,
)


class ModelLoadError(RuntimeError):
    """Raised when a required model file cannot be loaded."""


def _check_file(path: Path, description: str) -> None:
    """Validate that a model file exists on disk.

    Parameters
    ----------
    path:
        Path to the file.
    description:
        Human-readable description for error messages.
    """
    if not path.is_file():
        raise ModelLoadError(
            f"Missing {description} file: '{path}'.\n"
            "Please download the pre-trained models (Tal Hassner & Gil Levi\n"
            "Adience age/gender models and the OpenCV face detector) and place\n"
            "them under 'src/gender_age_detection/models/'."
        )


def load_face_detector() -> cv2.dnn_Net:
    """Load the OpenCV DNN face detector.

    Returns
    -------
    cv2.dnn_Net
        Initialized Caffe-based SSD face detector.
    """
    _check_file(FACE_PROTO, "face detector prototxt")
    _check_file(FACE_MODEL, "face detector caffemodel")

    net = cv2.dnn.readNetFromCaffe(str(FACE_PROTO), str(FACE_MODEL))
    return net


def load_age_classifier() -> cv2.dnn_Net:
    """Load the age classification CNN."""
    _check_file(AGE_PROTO, "age classifier prototxt")
    _check_file(AGE_MODEL, "age classifier caffemodel")

    net = cv2.dnn.readNetFromCaffe(str(AGE_PROTO), str(AGE_MODEL))
    return net


def load_gender_classifier() -> cv2.dnn_Net:
    """Load the gender classification CNN."""
    _check_file(GENDER_PROTO, "gender classifier prototxt")
    _check_file(GENDER_MODEL, "gender classifier caffemodel")

    net = cv2.dnn.readNetFromCaffe(str(GENDER_PROTO), str(GENDER_MODEL))
    return net


def load_all_models() -> Tuple[cv2.dnn_Net, cv2.dnn_Net, cv2.dnn_Net]:
    """Convenience helper to load all three networks at once.

    Returns
    -------
    (face_net, age_net, gender_net)
    """
    face_net = load_face_detector()
    age_net = load_age_classifier()
    gender_net = load_gender_classifier()
    return face_net, age_net, gender_net
