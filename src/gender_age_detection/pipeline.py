#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Gender and Age Detection with OpenCV
File: pipeline.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
End-to-end pipeline for gender and age detection. Defines dataclasses
(FaceBox, FacePrediction) and the high-level GenderAgeDetector class that
orchestrates:
- Face detection (OpenCV DNN SSD)
- Face cropping and preprocessing
- Gender classification (Male/Female)
- Age bucket classification (Adience age ranges)
- Optional visualization helpers for drawing predictions.

Usage:
from gender_age_detection import GenderAgeDetector
import cv2

image = cv2.imread("path/to/image.jpg")
detector = GenderAgeDetector(confidence_threshold=0.7)
predictions = detector.predict(image)
annotated = GenderAgeDetector.draw_predictions(image, predictions)

Notes:
- Expects BGR images as returned by cv2.imread or cv2.VideoCapture.
- Uses MODEL_MEAN_VALUES and label definitions from config.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from .config import (
    AGE_BUCKETS,
    DEFAULT_CONFIDENCE_THRESHOLD,
    GENDER_LABELS,
    MODEL_MEAN_VALUES,
)
from .models import load_all_models


@dataclass
class FaceBox:
    """Bounding box information for a detected face.

    Coordinates are in `(x1, y1, x2, y2)` image space.
    """

    id: int
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float


@dataclass
class FacePrediction:
    """Full prediction for a detected face."""

    id: int
    box: FaceBox
    gender_label: str
    gender_confidence: float
    age_label: str
    age_confidence: float


class GenderAgeDetector:
    """High-level interface for gender and age detection.

    Parameters
    ----------
    confidence_threshold:
        Minimum confidence for the face detector to accept a detection.
    load_models:
        If ``False``, skips model loading (useful for unit tests). In that
        case, most methods will raise if you attempt to run inference.
    """

    def __init__(
        self,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        load_models: bool = True,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self._face_net = None
        self._age_net = None
        self._gender_net = None

        if load_models:
            self._face_net, self._age_net, self._gender_net = load_all_models()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @property
    def is_ready(self) -> bool:
        """Return True if all networks are loaded."""
        return all(
            (
                self._face_net is not None,
                self._age_net is not None,
                self._gender_net is not None,
            )
        )

    def _ensure_ready(self) -> None:
        if not self.is_ready:
            raise RuntimeError(
                "Models are not loaded. Instantiate 'GenderAgeDetector' with "
                "load_models=True or call 'reload_models()'."
            )

    def reload_models(self) -> None:
        """(Re)load all underlying networks from disk."""
        self._face_net, self._age_net, self._gender_net = load_all_models()

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def detect_faces(self, image: np.ndarray) -> List[FaceBox]:
        """Run face detection on a BGR image.

        Parameters
        ----------
        image:
            Input image in BGR format (as returned by ``cv2.imread`` or
            OpenCV video capture).

        Returns
        -------
        list of :class:`FaceBox`
        """
        self._ensure_ready()

        (h, w) = image.shape[:2]
        blob = cv2.dnn.blobFromImage(
            image,
            scalefactor=1.0,
            size=(300, 300),
            mean=(104.0, 177.0, 123.0),
            swapRB=False,
            crop=False,
        )

        self._face_net.setInput(blob)
        detections = self._face_net.forward()

        faces: List[FaceBox] = []
        face_id = 0

        for i in range(detections.shape[2]):
            confidence = float(detections[0, 0, i, 2])
            if confidence < self.confidence_threshold:
                continue

            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x1, y1, x2, y2) = box.astype("int")

            # Clamp to image bounds
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w - 1, x2)
            y2 = min(h - 1, y2)

            faces.append(
                FaceBox(
                    id=face_id,
                    x1=int(x1),
                    y1=int(y1),
                    x2=int(x2),
                    y2=int(y2),
                    confidence=confidence,
                )
            )
            face_id += 1

        return faces

    def _classify_face(self, face_img: np.ndarray) -> Tuple[str, float, str, float]:
        """Classify a single cropped face image.

        Returns
        -------
        (gender_label, gender_conf, age_label, age_conf)
        """
        self._ensure_ready()

        blob = cv2.dnn.blobFromImage(
            image=face_img,
            scalefactor=1.0,
            size=(227, 227),
            mean=MODEL_MEAN_VALUES,
            swapRB=False,
        )

        # Gender
        self._gender_net.setInput(blob)
        gender_preds = self._gender_net.forward().flatten()
        gender_idx = int(gender_preds.argmax())
        gender_label = GENDER_LABELS[gender_idx]
        gender_conf = float(gender_preds[gender_idx])

        # Age
        self._age_net.setInput(blob)
        age_preds = self._age_net.forward().flatten()
        age_idx = int(age_preds.argmax())
        age_label = AGE_BUCKETS[age_idx]
        age_conf = float(age_preds[age_idx])

        return gender_label, gender_conf, age_label, age_conf

    def predict(self, image: np.ndarray) -> List[FacePrediction]:
        """Run the full pipeline on an image.

        Parameters
        ----------
        image:
            Input BGR image.

        Returns
        -------
        list of :class:`FacePrediction`
        """
        faces = self.detect_faces(image)
        predictions: List[FacePrediction] = []

        for face in faces:
            face_img = image[face.y1 : face.y2, face.x1 : face.x2].copy()
            if face_img.size == 0:
                # Skip degenerate crops
                continue

            gender_label, gender_conf, age_label, age_conf = self._classify_face(
                face_img
            )

            predictions.append(
                FacePrediction(
                    id=face.id,
                    box=face,
                    gender_label=gender_label,
                    gender_confidence=gender_conf,
                    age_label=age_label,
                    age_confidence=age_conf,
                )
            )

        return predictions

    # ------------------------------------------------------------------
    # Visualization helpers
    # ------------------------------------------------------------------

    @staticmethod
    def draw_predictions(
        image: np.ndarray, predictions: List[FacePrediction]
    ) -> np.ndarray:
        """Draw bounding boxes and labels onto a copy of the image.

        Returns
        -------
        np.ndarray
            Annotated image.
        """
        annotated = image.copy()
        for pred in predictions:
            box = pred.box
            label = f"{pred.gender_label}, {pred.age_label}"

            cv2.rectangle(
                annotated, (box.x1, box.y1), (box.x2, box.y2), (0, 255, 0), 2
            )
            cv2.putText(
                annotated,
                label,
                (box.x1, max(0, box.y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        return annotated
