#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Gender and Age Detection with OpenCV
File: cli.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Typer-based command line interface for the gender_age_detection package.
Provides two main subcommands:
- gender-age-detect image  : run detection on a single image file
- gender-age-detect webcam : run detection on a webcam stream in real time.

Usage:
# After installing the project (pip install -e .):
gender-age-detect image path/to/image.jpg --output annotated.jpg --min-confidence 0.7
gender-age-detect webcam --device 0 --min-confidence 0.7

Notes:
- Uses rich for nicer terminal output and error messages.
- Internally uses GenderAgeDetector from pipeline.py.
- Press 'q' in the webcam window to exit the live demo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import typer
from rich.console import Console
from rich.traceback import install as install_rich_traceback

from .pipeline import GenderAgeDetector

app = typer.Typer(add_completion=False, help="Gender and age detection with OpenCV DNN")
console = Console()
install_rich_traceback()


def _ensure_image_exists(path: Path) -> None:
    if not path.is_file():
        console.print(f"[red]Input image not found:[/red] {path}")
        raise typer.Exit(code=1)


@app.command()
def image(
    input_path: Path = typer.Argument(
        ..., exists=True, readable=True, help="Path to input image"
    ),
    output_path: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Where to save the annotated image (defaults to '<name>_annotated.ext')",
    ),
    min_confidence: float = typer.Option(
        0.7,
        "--min-confidence",
        min=0.0,
        max=1.0,
        help="Minimum face detection confidence",
    ),
) -> None:
    """Run gender & age detection on a single image file."""
    _ensure_image_exists(input_path)

    console.rule("[bold cyan]Gender & Age Detection (Image)")
    console.print(f"Loading image from [green]{input_path}[/green] ...")

    image_bgr = cv2.imread(str(input_path))
    if image_bgr is None:
        console.print("[red]Failed to read image. Is the file a valid image?[/red]")
        raise typer.Exit(code=1)

    detector = GenderAgeDetector(confidence_threshold=min_confidence)
    predictions = detector.predict(image_bgr)

    if not predictions:
        console.print("[yellow]No faces detected.[/yellow]")
    else:
        console.print(f"Detected [bold]{len(predictions)}[/bold] face(s).")
        for p in predictions:
            console.print(
                f" • Face #{p.id}: {p.gender_label} ({p.gender_confidence:.2f}), "
                f"{p.age_label} ({p.age_confidence:.2f})"
            )

    annotated = GenderAgeDetector.draw_predictions(image_bgr, predictions)

    if output_path is None:
        output_path = input_path.with_name(
            input_path.stem + "_annotated" + input_path.suffix
        )

    cv2.imwrite(str(output_path), annotated)
    console.print(f"Annotated image saved to [green]{output_path}[/green]")


@app.command()
def webcam(
    device: int = typer.Option(0, "--device", "-d", help="Webcam device index"),
    min_confidence: float = typer.Option(
        0.7,
        "--min-confidence",
        min=0.0,
        max=1.0,
        help="Minimum face detection confidence",
    ),
    display_width: int = typer.Option(
        960,
        "--width",
        help="Optional width to resize display frames (keeps aspect ratio)",
    ),
) -> None:
    """Run gender & age detection on webcam feed in real time."""
    console.rule("[bold cyan]Gender & Age Detection (Webcam)")
    console.print("Press [bold]q[/bold] in the window to quit.")

    cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        console.print(f"[red]Could not open webcam device {device}[/red]")
        raise typer.Exit(code=1)

    detector = GenderAgeDetector(confidence_threshold=min_confidence)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                console.print("[red]Failed to read frame from webcam.[/red]")
                break

            predictions = detector.predict(frame)
            annotated = GenderAgeDetector.draw_predictions(frame, predictions)

            if display_width > 0:
                h, w = annotated.shape[:2]
                scale = display_width / float(w)
                annotated = cv2.resize(annotated, (display_width, int(h * scale)))

            cv2.imshow("Gender & Age Detection", annotated)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":  # pragma: no cover
    app()
