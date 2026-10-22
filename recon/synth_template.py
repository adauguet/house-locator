"""Synthetic orthophoto-style template from the reconstructed geometry (0.25 m/px, 28 m)."""
import numpy as np, cv2
from PIL import Image
CELL, EXT = 0.25, 14.0; n = int(2 * EXT / CELL)
rng = np.random.default_rng(0)
def px(xm, ym): return int((xm + EXT) / CELL), int((ym + EXT) / CELL)
def rect(img, x0, y0, x1, y1, col): cv2.rectangle(img, px(x0, y0), px(x1, y1), col, -1)
def noise(img, amt): return np.clip(img.astype(float) + rng.normal(0, amt, img.shape), 0, 255).astype(np.uint8)

# ground: dry summer lawn everywhere (BD ORTHO was flown in summer)
img = np.zeros((n, n, 3), np.uint8); img[:] = (120, 140, 80)
img = noise(img, 10)
# gravel court beyond the gable end (end A at x=-6), one level down, with the curved wall
rect(img, -14, -7, -6.5, 6, (205, 195, 170))
# lawn side (y<0 is the garden side); a slightly greener patch
rect(img, -6, -14, 14, -5.5, (115, 145, 75))
# house: 12 x 10 footprint, ridge along x, gable at x=-6, hip at x=+6
L, W = 12.0, 10.0
sun = (0.6, -0.8)  # sun from south-south-west in image terms (y down = south): lit slope faces sun
lit, shade = (92, 94, 100), (58, 60, 68)      # slate: lit and shaded slopes
rect(img, -L/2, -W/2, L/2, 0, lit)            # south slope
rect(img, -L/2, 0, L/2, W/2, shade)           # north slope
# hip triangle at end B
tri = np.array([px(L/2, -W/2), px(L/2, W/2), px(L/2 - W/2, 0)], np.int32); cv2.fillPoly(img, [tri], (75, 77, 84))
# ridge line, slightly lighter
cv2.line(img, px(-L/2, 0), px(L/2 - W/2, 0), (120, 122, 128), 1)
# lower annex on the north side at the gable end (the notch in the height map)
rect(img, -L/2, W/2, -L/2 + 4.0, W/2 + 2.5, (70, 72, 80))
# velux: 3 per slope, pale blue-grey
for x in (-3.5, -0.5, 2.5):
    rect(img, x, -W/4 - 0.4, x + 0.8, -W/4 + 0.6, (150, 165, 180)); rect(img, x + 0.5, W/4 - 0.6, x + 1.3, W/4 + 0.4, (130, 140, 155))
# chimneys
rect(img, -L/2 + 0.2, -0.4, -L/2 + 0.9, 0.4, (190, 170, 140)); rect(img, L/2 - W/2 - 0.9, -0.4, L/2 - W/2 - 0.2, 0.4, (190, 170, 140))
# deck on the garden side, grey wood, with the blue rail as a thin edge
rect(img, -2.0, -W/2 - 3.5, 3.5, -W/2, (150, 140, 125)); cv2.line(img, px(-2.0, -W/2 - 3.5), px(3.5, -W/2 - 3.5), (60, 130, 200), 1)
# cast shadow of the house towards the north-east (sun from SSW): dark wedge
sh = np.zeros((n, n), np.uint8); cv2.fillPoly(sh, [np.array([px(-L/2, W/2 + 2.5), px(-L/2 + 4, W/2 + 2.5), px(-L/2 + 4 + 1.5, W/2 + 5.5), px(L/2 + 1.5, W/2 + 5.5), px(L/2 + 1.5, W/2 - 0.5), px(L/2, W/2)], np.int32)], 255)
img[sh > 0] = (img[sh > 0] * 0.55).astype(np.uint8)
# trees: dark green blobs with their own shadows (birch by the deck, big tree by the gravel, two in the lawn)
for (x, y, r) in [(5.5, -8.5, 3.5), (-9.5, -9.0, 4.0), (8.0, -3.0, 2.5), (-4.0, -12.0, 3.0)]:
    cx, cy = px(x, y); rr = int(r / CELL)
    cv2.circle(img, (cx + int(0.6 * rr), cy + int(0.8 * rr)), rr, (60, 75, 40), -1)   # shadow
    cv2.circle(img, (cx, cy), rr, (55, 95, 45), -1)
# palm next to the deck
cv2.circle(img, px(4.5, -7.0), int(1.5 / CELL), (70, 120, 60), -1)
# hedges along the garden boundary
rect(img, -14, -14, 14, -13.0, (45, 80, 40))
img = cv2.GaussianBlur(noise(img, 6), (0, 0), 0.7)
Image.fromarray(img).save("recon/out/example/synth_template.png")
Image.fromarray(img).resize((n * 5, n * 5), Image.NEAREST).save("recon/out/example/synth_template_preview.png")
# side by side with the sparse VGGT template and a real crop at the same scale
raw = np.array(Image.open("recon/out/example/template_rgb.png").convert("RGB"))
crop = np.array(Image.open("recon/out/crops26027/26027000AA0001.png").convert("RGB")); o = (crop.shape[0] - n) // 2; crop = crop[o:o+n, o:o+n]
k = 4; tiles = [cv2.resize(t, (n * k, n * k), interpolation=cv2.INTER_NEAREST) for t in (raw, img, crop)]
sheet = np.full((n * k + 30, n * k * 3 + 40, 3), 25, np.uint8)
for i, t in enumerate(tiles): sheet[30:, i * (n * k + 20):i * (n * k + 20) + n * k] = t
for i, lab in enumerate(["VGGT point render (what was matched)", "synthetic template (same geometry)", "real orthophoto crop, 28 m, for scale"]):
    cv2.putText(sheet, lab, (i * (n * k + 20) + 5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
Image.fromarray(sheet).save("recon/out/example/template_comparison.png"); print("ok", sheet.shape)
