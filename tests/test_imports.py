#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Gender and Age Detection with OpenCV
File: test_imports.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Pytest smoke tests for the gender_age_detection package. Verifies that:
- The package imports correctly.
- GenderAgeDetector can be constructed with load_models=False.
- The draw_predictions helper runs without crashing on a dummy image.

Usage:
pytest

Notes:
- These tests do NOT require the Caffe model files to be present.
- Intended as fast checks for CI and local development.
"""

from __future__ import annotations

import importlib

import numpy as np


def test_import_package() -> None:
    module = importlib.import_module("gender_age_detection")
    assert hasattr(module, "GenderAgeDetector")


def test_detector_initialization_without_models() -> None:
    from gender_age_detection import GenderAgeDetector

    detector = GenderAgeDetector(load_models=False)
    assert detector is not None


def test_draw_predictions_does_not_crash() -> None:
    from gender_age_detection import GenderAgeDetector
    from gender_age_detection.pipeline import FaceBox, FacePrediction

    dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)
    box = FaceBox(id=0, x1=10, y1=10, x2=50, y2=50, confidence=0.99)
    pred = FacePrediction(
        id=0,
        box=box,
        gender_label="Male",
        gender_confidence=0.9,
        age_label="(25-32)",
        age_confidence=0.85,
    )

    annotated = GenderAgeDetector.draw_predictions(dummy_image, [pred])
    assert annotated.shape == dummy_image.shape
