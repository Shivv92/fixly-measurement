"""Generate a printable 150 mm x 150 mm DICT_4X4_50 ArUco marker (ID 0) at 300 DPI."""

from pathlib import Path
import cv2
import numpy as np

OUTPUT = Path("outputs/fixly_aruco_150mm_300dpi.png")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

# 150 mm at 300 DPI = 1772 px; add a 25 mm white quiet-zone border (~295 px each side).
marker_px = 1772
border_px = 295

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
marker = cv2.aruco.generateImageMarker(aruco_dict, 0, marker_px)
canvas = np.full((marker_px + 2 * border_px, marker_px + 2 * border_px), 255, dtype=np.uint8)
canvas[border_px : border_px + marker_px, border_px : border_px + marker_px] = marker

cv2.imwrite(str(OUTPUT), canvas)
print(f"Saved printable 150mm ArUco marker to {OUTPUT} (print at 100% scale / no fit-to-page).")