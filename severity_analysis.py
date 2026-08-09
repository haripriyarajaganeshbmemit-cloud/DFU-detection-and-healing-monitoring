"""
Wound Severity Analysis module.

Estimates ulcer severity (Mild / Moderate / Severe) from a single foot image
using a simple heuristic: the wound region is segmented via HSV colour
thresholding, and its area as a percentage of the total image area is used
to bucket severity.

NOTE (honest limitation -- mention this in your report): This is a heuristic,
not a clinically validated severity scale. A more rigorous version would use
DFUC2021-style ischaemia/infection labels, or a segmentation model trained on
severity-graded data. This heuristic is a practical, defensible baseline for
a final-year project scope.
"""

import cv2
import numpy as np

# Severity thresholds as % of total image area covered by the detected wound.
# These are reasonable starting points -- tune them against a few sample
# images from your dataset and mention that tuning process in your report.
MILD_THRESHOLD = 3.0       # < 3% of image area  -> Mild
MODERATE_THRESHOLD = 8.0   # 3-8% of image area   -> Moderate
                            # > 8% of image area   -> Severe


def segment_wound(image_bgr, lower_hsv=None, upper_hsv=None):
    """
    Segments the wound region from a foot image using HSV colour thresholding.
    Wounds/ulcers typically appear as reddish/darker irregular patches on skin.

    Returns:
        mask: Binary mask highlighting the segmented wound region.
        largest_contour: The largest detected contour (assumed to be the
                          wound), or None if nothing was detected.
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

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

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    largest_contour = None
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)

    return mask, largest_contour


def classify_severity_from_array(image_bgr):
    """
    Classifies wound severity directly from an already-loaded BGR image array
    (useful when the caller -- e.g. a Streamlit app -- already has the image
    in memory and doesn't want to re-read it from disk).

    Returns:
        result: dict with area_px, area_percent, severity, contour
    """
    total_area = image_bgr.shape[0] * image_bgr.shape[1]
    _, contour = segment_wound(image_bgr)

    area_px = cv2.contourArea(contour) if contour is not None else 0.0
    area_percent = (area_px / total_area) * 100 if total_area > 0 else 0.0

    if area_percent < MILD_THRESHOLD:
        severity = "Mild"
    elif area_percent < MODERATE_THRESHOLD:
        severity = "Moderate"
    else:
        severity = "Severe"

    return {
        "area_px": area_px,
        "area_percent": round(area_percent, 2),
        "severity": severity,
        "contour": contour,
    }


def classify_severity(image_path):
    """
    Loads an image from disk and classifies its wound severity.

    Returns:
        result: dict with area_px, area_percent, severity, contour, image_bgr
    """
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image at path: {image_path}")

    result = classify_severity_from_array(image_bgr)
    result["image_bgr"] = image_bgr
    return result


if __name__ == "__main__":
    # ---- DEMO USAGE ----
    import sys

    demo_path = sys.argv[1] if len(sys.argv) > 1 else "sample_images/ulcer_sample.jpg"

    try:
        demo_result = classify_severity(demo_path)
        print(f"Wound area: {demo_result['area_px']:.0f}px "
              f"({demo_result['area_percent']}% of image)")
        print(f"Severity: {demo_result['severity']}")
    except FileNotFoundError as e:
        print(e)
        print("Usage: python severity_analysis.py <path_to_image>")
