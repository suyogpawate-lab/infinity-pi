#!/usr/bin/env python3
"""Deprecated: PI15 is trained from scratch by the native C implementation.

This file intentionally refuses to load any pretrained model. Use
pi_full/native/pi15_v2.c and the native GitHub Actions workflow instead.
"""
raise SystemExit(
    "The former SmolLM2/LoRA trainer is retired. PI15 uses its own "
    "from-scratch native architecture: pi_full/native/pi15_v2.c. "
    "Run the PI15 native training workflow."
)
