#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Gender and Age Detection with OpenCV
File: __init__.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Package entry point for the gender_age_detection project. Exposes the high-level
GenderAgeDetector class and package version information.

Usage:
from gender_age_detection import GenderAgeDetector

Notes:
- This module is not intended to be executed directly.
- See pipeline.py for the full implementation of the detection pipeline.
"""

from __future__ import annotations

from .pipeline import GenderAgeDetector

__all__ = ["GenderAgeDetector", "__version__"]

__version__ = "0.1.0"
