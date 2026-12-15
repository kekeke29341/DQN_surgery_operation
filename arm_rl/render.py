"""Visualisation helpers: SVG state drawing and a small raster observation.

The original 2017 code rendered the arm and targets with OpenCV at 800x1024
and fed those images to a convolutional DQN.  The state-based learner here
does not need pixels, but these renderers keep the visual debugging path and
show what an image-based policy sees.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .env import ArmReachEnv


def _line_points(p0: np.ndarray, p1: np.ndarray, n: int = 40) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)[:, None]
    return p0[None, :] * (1.0 - t) + p1[None, :] * t


def render_raster(env: ArmReachEnv, size: int = 64) -> np.ndarray:
    """Return an RGB uint8 image (size x size x 3) of the current arm state."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    reach = env.params.link1 + env.params.link2

    def to_pixel(point: np.ndarray) -> tuple[int, int] | None:
        x = (point[0] / reach + 1.0) * 0.5 * (size - 1)
        y = (1.0 - point[1] / reach) * 0.5 * (size - 1)
        if not (0 <= x < size and 0 <= y < size):
            return None
        return int(round(x)), int(round(y))

    origin = np.zeros(2)
    elbow = np.array([env.params.link1 * np.cos(env.theta1), env.params.link1 * np.sin(env.theta1)])
    ee = env.forward_kinematics()
    for p0, p1, colour in ((origin, elbow, (60, 160, 255)), (elbow, ee, (60, 220, 140))):
        for point in _line_points(p0, p1, 64):
            px = to_pixel(point)
            if px is None:
                continue
            x, y = px
            img[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2] = colour
    target_px = to_pixel(env.target)
    if target_px is not None:
        x, y = target_px
        img[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3] = (230, 70, 60)
    return img


def render_svg(env: ArmReachEnv, path: str | Path | None = None) -> str:
    """Return an SVG drawing of the arm and target (world frame, metres)."""
    reach = env.params.link1 + env.params.link2
    scale = 300.0 / reach
    cx, cy = 320.0, 300.0

    def sx(x: float) -> float:
        return cx + x * scale

    def sy(y: float) -> float:
        return cy - y * scale

    elbow = np.array([env.params.link1 * np.cos(env.theta1), env.params.link1 * np.sin(env.theta1)])
    ee = env.forward_kinematics()
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="600" viewBox="0 0 640 600">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{reach * scale:.1f}" fill="none" stroke="#dddddd" stroke-dasharray="4 4"/>',
        f'<line x1="{sx(0):.1f}" y1="{sy(0):.1f}" x2="{sx(elbow[0]):.1f}" y2="{sy(elbow[1]):.1f}" stroke="#3b82f6" stroke-width="10" stroke-linecap="round"/>',
        f'<line x1="{sx(elbow[0]):.1f}" y1="{sy(elbow[1]):.1f}" x2="{sx(ee[0]):.1f}" y2="{sy(ee[1]):.1f}" stroke="#10b981" stroke-width="8" stroke-linecap="round"/>',
        f'<circle cx="{sx(0):.1f}" cy="{sy(0):.1f}" r="8" fill="#111827"/>',
        f'<circle cx="{sx(ee[0]):.1f}" cy="{sy(ee[1]):.1f}" r="6" fill="#10b981"/>',
        f'<circle cx="{sx(float(env.target[0])):.1f}" cy="{sy(float(env.target[1])):.1f}" r="10" fill="#ef4444"/>',
        f'<text x="20" y="580" font-family="sans-serif" font-size="13" fill="#374151">'
        f'distance={env._distance():.3f} m  steps={env.steps}</text>',
        "</svg>",
    ]
    svg = "\n".join(parts)
    if path is not None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(svg, encoding="utf-8")
    return svg
