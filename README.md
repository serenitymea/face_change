# Face Swap — Real-Time Pipeline

A lightweight real-time face swap pipeline focused on stable masking, smooth temporal behavior, and natural-looking blending.


## Overview

This project provides face swapping pipeline built around MediaPipe landmarks, adaptive color correction, and multi-band blending.  
Designed for experimentation, research, and future GAN integration.


## Features

- **Face Detection + 468 Landmarks** (MediaPipe)
- **Face Alignment** with stable tracking
- **Smooth Mask Stabilization** (center + scale buffers)
- **Color Correction:** LAB, YCrCb, histogram matching
- **Multi-Band Blending** using Laplacian pyramids
- **Temporal Smoothing** to remove jitter
- **Film Grain Effect** for more natural visuals
- **CPU-Friendly**, GPU optional via PyTorch


## Requirements

- Python 3.8+
- OpenCV 4.5+
- MediaPipe 0.10+
- PyTorch 1.13+
- NumPy


## Notes

- GAN components are included for future training, but not required for basic face swapping.
- Works on CPU by default; can run on GPU with PyTorch device selection.
- Ideal for prototyping and experimenting with real-time face manipulation.
