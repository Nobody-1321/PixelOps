"""
Reinhard Color Transfer utilities.

This module provides:
- Robust BGR ↔ CIE Lab (real-valued) conversions
- Classic Reinhard color transfer (Reinhard et al., 2001)
- A controlled variant with partial blending and stability controls

All functions operate on BGR images in uint8 format, following OpenCV
conventions.
"""

import cv2
import numpy as np

#============================================================
#Internal validation utilities
#============================================================


def _validate_bgr_image(img: np.ndarray, name: str = "image") -> None:
    """
    Validate that an image is a BGR uint8 image with shape (H, W, 3).

    Parameters
    ----------
    img : np.ndarray
        Input image.
    name : str
        Name used in error messages.

    Raises
    ------
    TypeError
        If img is not a numpy array.
    ValueError
        If shape or dtype are invalid.
    """
    if not isinstance(img, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray")

    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"{name} must have shape (H, W, 3)")

    if img.dtype != np.uint8:
        raise ValueError(f"{name} must be of dtype uint8")

def _validate_lab_real_image(lab: np.ndarray, name: str = "lab") -> None:
    """
    Validate a real-valued Lab image.

    Parameters
    ----------
    lab : np.ndarray
        Lab image.
    name : str
        Name used in error messages.

    Raises
    ------
    TypeError
        If lab is not a numpy array.
    ValueError
        If shape or dtype are invalid.
    """
    if not isinstance(lab, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray")

    if lab.ndim != 3 or lab.shape[2] != 3:
        raise ValueError(f"{name} must have shape (H, W, 3)")

    if lab.dtype not in (np.float32, np.float64):
        raise ValueError(f"{name} must be float32 or float64")

# ============================================================
# Color space conversions
# ============================================================

def bgr_to_lab_real(bgr: np.ndarray) -> np.ndarray:
    """
    Convert a BGR uint8 image to real-valued CIE Lab.

    Parameters
    ----------
    bgr : np.ndarray
        BGR image in uint8 format with shape (H, W, 3).

    Returns
    -------
    lab : np.ndarray
        Real-valued Lab image in float32:
        - L* in [0, 100]
        - a* in [-128, 127]
        - b* in [-128, 127]

    Notes
    -----
    OpenCV represents Lab as uint8 with:
    - L in [0, 255]
    - a, b in [0, 255] with an offset of 128

    This function converts OpenCV Lab to the standard CIE Lab ranges.
    """
    _validate_bgr_image(bgr, "bgr")

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1] -= 128.0
    lab[..., 2] -= 128.0

    return lab

def lab_real_to_bgr(lab: np.ndarray) -> np.ndarray:
    """
    Convert a real-valued CIE Lab image to BGR uint8.

    Parameters
    ----------
    lab : np.ndarray
        Real-valued Lab image in float32 or float64:
        - L* in [0, 100]
        - a* in [-128, 127]
        - b* in [-128, 127]

    Returns
    -------
    np.ndarray
        BGR image in uint8 format with shape (H, W, 3).

    Notes
    -----
    - Values are clipped to valid Lab ranges before conversion.
    - Converts back to OpenCV's uint8 Lab representation internally.
    """
    _validate_lab_real_image(lab, "lab")

    lab_cv = lab.astype(np.float32, copy=True)

    lab_cv[..., 0] = np.clip(lab_cv[..., 0], 0.0, 100.0)
    lab_cv[..., 1] = np.clip(lab_cv[..., 1], -128.0, 127.0)
    lab_cv[..., 2] = np.clip(lab_cv[..., 2], -128.0, 127.0)

    lab_cv[..., 0] *= 255.0 / 100.0
    lab_cv[..., 1] += 128.0
    lab_cv[..., 2] += 128.0

    lab_cv = np.clip(lab_cv, 0, 255).astype(np.uint8)

    return cv2.cvtColor(lab_cv, cv2.COLOR_LAB2BGR)

# ============================================================
# Reinhard Color Transfer
# ============================================================

def reinhard_color_transfer(
    src_bgr: np.ndarray,
    tgt_bgr: np.ndarray,
    eps: float = 1e-5
) -> np.ndarray:
    """
    Perform classic Reinhard color transfer.

    The method matches the mean and standard deviation of the source
    image to those of the target image in CIE Lab space.

    Parameters
    ----------
    src_bgr : np.ndarray
        Source image in BGR uint8 format.
    tgt_bgr : np.ndarray
        Target image in BGR uint8 format.
    eps : float, optional
        Small constant for numerical stability.

    Returns
    -------
    out_bgr : np.ndarray
        Color-transferred image in BGR uint8 format.

    References
    ----------
    Reinhard et al., "Color Transfer between Images", IEEE CG&A, 2001.
    """
    _validate_bgr_image(src_bgr, "src_bgr")
    _validate_bgr_image(tgt_bgr, "tgt_bgr")

    src_lab = bgr_to_lab_real(src_bgr)
    tgt_lab = bgr_to_lab_real(tgt_bgr)

    out_lab = np.empty_like(src_lab, dtype=np.float32)

    for c in range(3):  # L*, a*, b*
        mu_s = np.mean(src_lab[..., c])
        mu_t = np.mean(tgt_lab[..., c])

        std_s = np.std(src_lab[..., c]) + eps
        std_t = np.std(tgt_lab[..., c]) + eps

        out_lab[..., c] = (src_lab[..., c] - mu_s) * (std_t / std_s) + mu_t

    out_lab[..., 0] = np.clip(out_lab[..., 0], 0.0, 100.0)
    out_lab[..., 1:] = np.clip(out_lab[..., 1:], -128.0, 127.0)

    return lab_real_to_bgr(out_lab)

# ============================================================
# Controlled Reinhard Color Transfer
# ============================================================

def reinhard_color_transfer_controlled(
    src_bgr: np.ndarray,
    tgt_bgr: np.ndarray,
    alpha_L: float = 0.3,
    alpha_ab: float = 0.6,
    clip_ratio: float = 3.0,
    eps: float = 1e-5
) -> np.ndarray:
    """
    Perform a controlled variant of Reinhard color transfer.

    This version extends the classic method by:
    - Partial blending between original and transferred colors
    - Independent control for luminance (L*) and chrominance (a*, b*)
    - Clipping of standard deviation ratios to avoid extreme amplification

    Parameters
    ----------
    src_bgr : np.ndarray
        Source image in BGR uint8 format.
    tgt_bgr : np.ndarray
        Target image in BGR uint8 format.
    alpha_L : float, optional
        Blending factor for L* channel (0 = identity, 1 = full transfer).
    alpha_ab : float, optional
        Blending factor for a* and b* channels.
    clip_ratio : float, optional
        Maximum allowed ratio between target and source standard deviations.
    eps : float, optional
        Small constant for numerical stability.

    Returns
    -------
    out_bgr : np.ndarray
        Color-transferred image in BGR uint8 format.
    """
    _validate_bgr_image(src_bgr, "src_bgr")
    _validate_bgr_image(tgt_bgr, "tgt_bgr")

    src_lab = bgr_to_lab_real(src_bgr)
    tgt_lab = bgr_to_lab_real(tgt_bgr)

    out_lab = np.empty_like(src_lab, dtype=np.float32)

    for c in range(3):  # L*, a*, b*
        mu_s = np.mean(src_lab[..., c])
        mu_t = np.mean(tgt_lab[..., c])

        std_s = np.std(src_lab[..., c]) + eps
        std_t = np.std(tgt_lab[..., c]) + eps

        ratio = std_t / std_s
        ratio = np.clip(ratio, 1.0 / clip_ratio, clip_ratio)

        transformed = (src_lab[..., c] - mu_s) * ratio + mu_t

        alpha = alpha_L if c == 0 else alpha_ab
        out_lab[..., c] = (1.0 - alpha) * src_lab[..., c] + alpha * transformed

    out_lab[..., 0] = np.clip(out_lab[..., 0], 0.0, 100.0)
    out_lab[..., 1:] = np.clip(out_lab[..., 1:], -127.0, 127.0)

    return lab_real_to_bgr(out_lab)


# ============================================================
# Shading Correction
# ============================================================

def _bgr_luminance(bgr: np.ndarray) -> np.ndarray:
    """
    Compute relative luminance from a BGR image.

    Parameters
    ----------
    bgr : np.ndarray
        BGR uint8 image.

    Returns
    -------
    np.ndarray
        Luminance image as float32.

    Notes
    -----
    Uses Rec. 709 luminance coefficients:

        Y = 0.2126 R + 0.7152 G + 0.0722 B
    """
    _validate_bgr_image(bgr, "bgr")

    b = bgr[..., 0].astype(np.float32)
    g = bgr[..., 1].astype(np.float32)
    r = bgr[..., 2].astype(np.float32)

    return (
        0.0722 * b +
        0.7152 * g +
        0.2126 * r
    )


def reinhard_shading_correction(
    src_bgr: np.ndarray,
    transferred_bgr: np.ndarray,
    tgt_bgr: np.ndarray,
    shading_shift: float = 0.0,
    eps: float = 1e-5,
    max_scale: float = 3.0
) -> np.ndarray:
    """
    Apply shading correction to a Reinhard color-transfer result.

    The function preserves the chromatic relationships produced by
    the color transfer while correcting the luminance structure.

    Parameters
    ----------
    src_bgr : np.ndarray
        Original source image in BGR uint8 format.

    transferred_bgr : np.ndarray
        Image produced by Reinhard color transfer.

    tgt_bgr : np.ndarray
        Target/reference image in BGR uint8 format.

    shading_shift : float, optional
        Amount of target shading to introduce.

        0.0 = preserve source shading.
        0.5 = halfway between source and target shading.
        1.0 = use target shading.

    eps : float, optional
        Numerical stability constant.

    max_scale : float, optional
        Maximum allowed luminance correction factor.

    Returns
    -------
    np.ndarray
        Shading-corrected BGR uint8 image.

    Notes
    -----
    The correction is performed in RGB/BGR luminance space rather
    than Lab L*, because the purpose is to correct the luminance
    produced by the final RGB image.

    The correction factor is:

        k(x,y) = Y_reference(x,y) / Y_transfer(x,y)

    and is applied equally to all three channels:

        RGB_corrected = RGB_transfer * k
    """

    _validate_bgr_image(src_bgr, "src_bgr")
    _validate_bgr_image(transferred_bgr, "transferred_bgr")
    _validate_bgr_image(tgt_bgr, "tgt_bgr")

    if src_bgr.shape != transferred_bgr.shape:
        raise ValueError(
            "src_bgr and transferred_bgr must have the same shape"
        )

    if not 0.0 <= shading_shift <= 1.0:
        raise ValueError(
            "shading_shift must be between 0.0 and 1.0"
        )

    if max_scale <= 0.0:
        raise ValueError(
            "max_scale must be greater than 0"
        )

    # --------------------------------------------------------
    # 1. Compute luminance
    # --------------------------------------------------------

    src_y = _bgr_luminance(src_bgr)
    transfer_y = _bgr_luminance(transferred_bgr)
    tgt_y = _bgr_luminance(tgt_bgr)

    # --------------------------------------------------------
    # 2. Match the global luminance level of the source
    #    to the target.
    # --------------------------------------------------------

    src_mean = np.mean(src_y)
    tgt_mean = np.mean(tgt_y)

    global_scale = tgt_mean / (src_mean + eps)

    source_shading = src_y * global_scale

    # --------------------------------------------------------
    # 3. Interpolate between source and target shading.
    #
    # shading_shift = 0 -> source shading
    # shading_shift = 1 -> target shading
    # --------------------------------------------------------

    reference_y = (
        (1.0 - shading_shift) * source_shading
        + shading_shift * tgt_y
    )

    # --------------------------------------------------------
    # 4. Calculate per-pixel correction factor.
    # --------------------------------------------------------

    scale = reference_y / (transfer_y + eps)

    scale = np.clip(
        scale,
        1.0 / max_scale,
        max_scale
    )

    # --------------------------------------------------------
    # 5. Apply the same scale to B, G and R.
    #
    # This changes intensity without changing the relative
    # chromaticity produced by Reinhard.
    # --------------------------------------------------------

    corrected = (
        transferred_bgr.astype(np.float32)
        * scale[..., None]
    )

    # --------------------------------------------------------
    # 6. Convert back to uint8.
    # --------------------------------------------------------

    corrected = np.clip(corrected, 0.0, 255.0)

    return corrected.astype(np.uint8)