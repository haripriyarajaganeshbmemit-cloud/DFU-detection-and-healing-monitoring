"""
Healing Progress Tracker for Diabetic Foot Ulcer images.

This module estimates the wound area from a foot ulcer photo using a simple
HSV colour-thresholding + contour detection approach (OpenCV), and compares
two images (e.g. Week 1 vs Week 4) taken of the same wound to compute the
percentage change in wound area -- used as a proxy "healing score".

NOTE (honest limitation, mention this in your report): This is a lightweight
heuristic segmentation approach suitable for a final-year project baseline.
For higher accuracy, this can be replaced with a trained segmentation model
(e.g. U-Net) as future work.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt


def segment_wound(image_bgr, lower_hsv=None, upper_hsv=None):
    """
    Segments the wound region from a foot image using HSV colour thresholding.
    Wounds/ulcers typically appear as reddish/darker irregular patches on skin.

    Args:
        image_bgr: Input image read via cv2.imread (BGR format).
        lower_hsv: Optional lower HSV bound for thresholding (default tuned
                    for red/dark wound tones).
        upper_hsv: Optional upper HSV bound for thresholding.

    Returns:
        mask: Binary mask (numpy array) highlighting the segmented wound region.
        largest_contour: The largest detected contour (assumed to be the
                          wound), or None if nothing was detected.
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    # Default HSV range tuned to catch reddish / dark wound tones.
    # Adjust these ranges based on your dataset's lighting conditions.
    if lower_hsv is None:
        lower_hsv = np.array([0, 40, 40])
    if upper_hsv is None:
        upper_hsv = np.array([15, 255, 255])

    mask1 = cv2.inRange(hsv, lower_hsv, upper_hsv)

    # Also capture wraparound red hues (170-180 in OpenCV's 0-180 H range)
    lower_hsv2 = np.array([170, 40, 40])
    upper_hsv2 = np.array([180, 255, 255])
    mask2 = cv2.inRange(hsv, lower_hsv2, upper_hsv2)

    mask = cv2.bitwise_or(mask1, mask2)

    # Clean up the mask with morphological operations
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    largest_contour = None
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)

    return mask, largest_contour


def calculate_wound_area(image_path):
    """
    Loads an image and calculates the wound area in pixels.

    Args:
        image_path: Path to the foot ulcer image.

    Returns:
        area_px: Wound area in pixels (float).
        contour: The detected contour (for visualization), or None.
        image_bgr: The loaded image (for visualization).
    """
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image at path: {image_path}")

    _, contour = segment_wound(image_bgr)

    area_px = cv2.contourArea(contour) if contour is not None else 0.0
    return area_px, contour, image_bgr


def compare_healing(before_path, after_path):
    """
    Compares wound area between two images of the same wound taken at
    different times, and computes the percentage reduction (healing score).

    Args:
        before_path: Path to the earlier image (e.g. Week 1).
        after_path: Path to the later image (e.g. Week 4).

    Returns:
        result: dict containing before_area_px, after_area_px,
                area_change_pct, and a healing_status label.
    """
    before_area, before_contour, before_img = calculate_wound_area(before_path)
    after_area, after_contour, after_img = calculate_wound_area(after_path)

    if before_area == 0:
        area_change_pct = 0.0
    else:
        area_change_pct = ((before_area - after_area) / before_area) * 100

    if area_change_pct > 5:
        status = "Healing (wound area decreased)"
    elif area_change_pct < -5:
        status = "Worsening (wound area increased)"
    else:
        status = "No significant change"

    result = {
        "before_area_px": before_area,
        "after_area_px": after_area,
        "area_change_pct": round(area_change_pct, 2),
        "healing_status": status,
    }
    return result


def visualize_healing(before_path, after_path):
    """
    Displays the before/after images side by side with the detected
    wound contour drawn on each, along with the computed healing summary.

    Returns:
        result: same dict as compare_healing().
    """
    before_area, before_contour, before_img = calculate_wound_area(before_path)
    after_area, after_contour, after_img = calculate_wound_area(after_path)

    before_vis = before_img.copy()
    after_vis = after_img.copy()

    if before_contour is not None:
        cv2.drawContours(before_vis, [before_contour], -1, (0, 255, 0), 3)
    if after_contour is not None:
        cv2.drawContours(after_vis, [after_contour], -1, (0, 255, 0), 3)

    before_vis_rgb = cv2.cvtColor(before_vis, cv2.COLOR_BGR2RGB)
    after_vis_rgb = cv2.cvtColor(after_vis, cv2.COLOR_BGR2RGB)

    result = compare_healing(before_path, after_path)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(before_vis_rgb)
    axes[0].set_title(f"Before\nArea: {before_area:.0f}px")
    axes[0].axis("off")

    axes[1].imshow(after_vis_rgb)
    axes[1].set_title(f"After\nArea: {after_area:.0f}px")
    axes[1].axis("off")

    fig.suptitle(f"Healing Change: {result['area_change_pct']}% | {result['healing_status']}")
    plt.tight_layout()
    plt.show()

    return result


if __name__ == "__main__":
    # ---- DEMO USAGE ----
    # Replace these paths with your actual before/after wound images.
    before_image_path = "sample_images/week1.jpg"
    after_image_path = "sample_images/week4.jpg"

    try:
        demo_result = visualize_healing(before_image_path, after_image_path)
        print("Healing Report:", demo_result)
    except FileNotFoundError as e:
        print(e)
        print("Please update 'before_image_path' and 'after_image_path' with valid image paths.")
