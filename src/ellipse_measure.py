"""
Convert a predicted segmentation mask into a head circumference measurement,
the same way a sonographer's manual ellipse trace is converted to HC.

Run directly for a sanity check with a synthetic mask:
    python src/ellipse_measure.py
"""
import math

import cv2
import numpy as np


def mask_to_ellipse(mask: np.ndarray):
    """Fit an ellipse to the largest contour in a binary mask.

    mask: 2D array, any dtype, nonzero = foreground (skull).
    Returns cv2.fitEllipse's ((cx, cy), (major_axis, minor_axis), angle_deg)
    or None if no contour was found (e.g. the model predicted an empty mask).
    """
    mask_u8 = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if len(largest) < 5:
        # cv2.fitEllipse needs at least 5 points
        return None

    return cv2.fitEllipse(largest)


def ellipse_circumference_px(ellipse) -> float:
    """Ramanujan's second approximation for ellipse circumference — the
    standard closed-form estimate used because there's no exact elementary
    formula for an ellipse's perimeter. Error is a tiny fraction of a
    percent for any realistic head shape (not a near-degenerate ellipse).

    ellipse: cv2.fitEllipse output ((cx,cy), (full_axis_1, full_axis_2), angle).
    Note OpenCV returns *full* axis lengths (diameters), so semi-axes = /2.
    """
    (_, _), (axis1, axis2), _ = ellipse
    a = axis1 / 2.0
    b = axis2 / 2.0
    h = ((a - b) ** 2) / ((a + b) ** 2)
    circumference = math.pi * (a + b) * (1 + (3 * h) / (10 + math.sqrt(4 - 3 * h)))
    return circumference


def predicted_hc_mm(mask: np.ndarray, pixel_size_mm: float, mask_resolution: int, original_resolution: tuple):
    """Full pipeline: mask (at model resolution) -> ellipse -> HC in mm.

    mask_resolution: the square size the mask is at (e.g. 256, matching IMG_SIZE
        in data_loader.py — the model outputs at this resolution, not the
        original image resolution).
    original_resolution: (height, width) of the *original* ultrasound image,
        which is what pixel_size_mm was calibrated against.
    pixel_size_mm: mm-per-pixel at the ORIGINAL resolution (from the HC18 CSV).

    Returns HC in mm, or None if no ellipse could be fit.
    """
    ellipse = mask_to_ellipse(mask)
    if ellipse is None:
        return None

    circumference_px_at_model_res = ellipse_circumference_px(ellipse)

    # Mask was resized from original_resolution down to mask_resolution, so a
    # 1px distance at model resolution corresponds to more than 1px at the
    # original resolution. Scale the pixel circumference back up before
    # applying pixel_size_mm (which is defined at ORIGINAL resolution).
    orig_h, orig_w = original_resolution
    scale_x = orig_w / mask_resolution
    scale_y = orig_h / mask_resolution
    # Ellipse isn't generally axis-aligned with resize scaling, so use the
    # average scale factor as a reasonable approximation (HC18 images are
    # nearly square-pixel already, so scale_x ~= scale_y in practice).
    avg_scale = (scale_x + scale_y) / 2.0

    circumference_px_at_orig_res = circumference_px_at_model_res * avg_scale
    return circumference_px_at_orig_res * pixel_size_mm


if __name__ == "__main__":
    # Synthetic sanity check: draw a known ellipse, measure it, compare to
    # the mathematically exact value.
    mask = np.zeros((256, 256), dtype=np.uint8)
    semi_major, semi_minor = 80, 50  # px, at "model resolution"
    cv2.ellipse(mask, (128, 128), (semi_major, semi_minor), 0, 0, 360, 255, -1)

    ellipse = mask_to_ellipse(mask)
    print(f"Fitted ellipse: {ellipse}")

    measured_circ_px = ellipse_circumference_px(ellipse)

    # Exact circumference via numerical integration for comparison
    from scipy import integrate
    a, b = semi_major, semi_minor
    def integrand(t):
        return math.sqrt((a * math.sin(t)) ** 2 + (b * math.cos(t)) ** 2)
    exact_circ, _ = integrate.quad(integrand, 0, 2 * math.pi)

    print(f"Ramanujan approx circumference (px): {measured_circ_px:.2f}")
    print(f"Exact (numerical integration) circumference (px): {exact_circ:.2f}")
    print(f"Error: {abs(measured_circ_px - exact_circ) / exact_circ * 100:.4f}%")

    # Full pipeline test: pretend original image was 512x512, pixel_size 0.15mm/px
    hc = predicted_hc_mm(mask, pixel_size_mm=0.15, mask_resolution=256, original_resolution=(512, 512))
    print(f"\nPredicted HC (mm), with 2x upscaling and 0.15mm/px: {hc:.2f}")
    expected = exact_circ * 2 * 0.15  # 2x scale factor from 256->512
    print(f"Expected: {expected:.2f}")
