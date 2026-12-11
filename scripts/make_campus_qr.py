"""Generate the phone QR codes shown next to the offline campus map.

Each QR opens Google Maps walking directions on the student's own phone.
Run once (no internet needed):  python scripts/make_campus_qr.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import qrcode  # noqa: E402
import qrcode.image.svg  # noqa: E402

from backend.campus_map import GPS, _gmaps_url  # noqa: E402

out = ROOT / "static" / "img" / "qr"
out.mkdir(parents=True, exist_ok=True)
for key in GPS:
    img = qrcode.make(_gmaps_url(key), image_factory=qrcode.image.svg.SvgPathFillImage, box_size=10, border=2)
    img.save(str(out / f"{key}.svg"))
    print(key, _gmaps_url(key))
