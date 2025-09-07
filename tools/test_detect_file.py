# tools/test_detect_file.py
import sys, cv2, os
from app import detection

p = sys.argv[1] if len(sys.argv) > 1 else None
if p is None:
    print("Usage: python tools/test_detect_file.py <image_path>")
    sys.exit(1)
img = cv2.imread(p)
if img is None:
    print("Failed to read", p); sys.exit(1)
crops = detection.detect_faces(img, debug=True)
print("Found crops:", len(crops))
for i, c in enumerate(crops):
    out = os.path.join("app/static/captures", f"debug_crop_{i}.jpg")
    cv2.imwrite(out, c)
    print("Wrote:", out)
