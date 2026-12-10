"""
extractor.py - core engine for the Image-to-Excel system.

Pipeline:  image -> preprocess -> OCR (Tesseract) -> lines -> field parsing -> DataFrame -> .xlsx
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd
import pytesseract
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from PIL import Image

import os, shutil
if os.name == "nt" and not shutil.which("tesseract"):
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

COLUMNS = ["Name", "Email", "Mobile No", "Address", "Zip", "State"]

INDIAN_STATES = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh", "Goa",
    "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka", "Kerala",
    "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya", "Mizoram", "Nagaland",
    "Odisha", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana", "Tripura",
    "Uttar Pradesh", "Uttarakhand", "West Bengal", "Andaman and Nicobar Islands",
    "Chandigarh", "Dadra and Nagar Haveli and Daman and Diu", "Delhi", "Jammu and Kashmir",
    "Ladakh", "Lakshadweep", "Puducherry",
]
US_STATES = [
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut",
    "Delaware", "Florida", "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa",
    "Kansas", "Kentucky", "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan",
    "Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire",
    "New Jersey", "New Mexico", "New York", "North Carolina", "North Dakota", "Ohio",
    "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island", "South Carolina", "South Dakota",
    "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington", "West Virginia",
    "Wisconsin", "Wyoming",
]
STATE_ABBR = {  # abbreviations are only matched when written in CAPS to avoid false hits
    "AP": "Andhra Pradesh", "MH": "Maharashtra", "MP": "Madhya Pradesh", "UP": "Uttar Pradesh",
    "TN": "Tamil Nadu", "KA": "Karnataka", "KL": "Kerala", "GJ": "Gujarat", "RJ": "Rajasthan",
    "WB": "West Bengal", "TS": "Telangana", "DL": "Delhi", "HR": "Haryana", "PB": "Punjab",
    "BR": "Bihar", "OD": "Odisha", "CG": "Chhattisgarh", "JH": "Jharkhand",
}

# ---------------------------------------------------------------- regexes
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")
# Indian mobile: optional +91 / 0, then 10 digits starting 6-9 (spaces/dashes tolerated)
MOBILE_RE = re.compile(r"(?<!\d)(?:\+?91[\s\-]?|0)?([6-9](?:[\s\-]?\d){9})(?!\d)")
ZIP_RE = re.compile(r"(?<!\d)([1-9]\d{5})(?!\d)")  # Indian PIN code (6 digits)
SERIAL_RE = re.compile(r"^\s*\d{1,5}\s*[.)\-:]?\s+")  # leading row numbers: "12 ", "3."
LABEL_RE = re.compile(
    r"^\s*(name|e-?mail|email id|mobile(?: no\.?)?|phone|contact|address|zip(?: code)?|pin(?: ?code)?|state)\s*[:\-]\s*(.*)$",
    re.I,
)

ADDRESS_CUES = {"flat", "plot", "house", "h.no", "hno", "no", "door", "sector", "near", "opp", "opposite", "at", "po",
                "post", "street", "st", "road", "rd", "lane", "nagar", "apt", "apartment", "building", "bldg", "block",
                "ward", "village", "vill", "dist", "tq", "tal", "colony", "society", "floor", "shop", "behind"}

_STATE_PATTERNS = sorted(
    [(s, re.compile(r"\b" + re.escape(s).replace(r"\ ", r"\s+") + r"\b", re.I)) for s in INDIAN_STATES + US_STATES],
    key=lambda t: -len(t[0]),  # longest first so "West Virginia" beats "Virginia"
)
_ABBR_PATTERNS = [(full, re.compile(r"\b" + ab + r"\b")) for ab, full in STATE_ABBR.items()]


# ---------------------------------------------------------------- image handling
def preprocess(pil_img: Image.Image, upscale_to: int = 2200) -> np.ndarray:
    """Grayscale -> upscale -> denoise -> adaptive threshold -> deskew."""
    img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    h, w = img.shape
    if max(h, w) < upscale_to:
        s = upscale_to / max(h, w)
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    img = cv2.fastNlMeansDenoising(img, None, h=10)
    img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 15)
    return _deskew(img)


def _deskew(img: np.ndarray) -> np.ndarray:
    coords = np.column_stack(np.where(img < 128))
    if len(coords) < 100:
        return img
    angle = cv2.minAreaRect(coords.astype(np.float32))[-1]
    angle = -(90 + angle) if angle < -45 else -angle
    if abs(angle) < 0.3 or abs(angle) > 15:  # ignore noise / implausible rotations
        return img
    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)


@dataclass
class OCRLine:
    text: str
    top: int
    height: int
    conf: float


def ocr_lines(img: np.ndarray, lang: str = "eng", psm: int = 6) -> list[OCRLine]:
    """Run Tesseract and group words into lines, keeping position and confidence."""
    d = pytesseract.image_to_data(img, lang=lang, config=f"--oem 3 --psm {psm}", output_type=pytesseract.Output.DICT)
    groups: dict[tuple, list[int]] = {}
    for i, word in enumerate(d["text"]):
        if word.strip() and float(d["conf"][i]) >= 0:
            groups.setdefault((d["block_num"][i], d["par_num"][i], d["line_num"][i]), []).append(i)
    lines = []
    for idxs in groups.values():
        idxs.sort(key=lambda i: d["left"][i])
        lines.append(OCRLine(
            text=" ".join(d["text"][i] for i in idxs),
            top=min(d["top"][i] for i in idxs),
            height=max(d["height"][i] for i in idxs),
            conf=float(np.mean([float(d["conf"][i]) for i in idxs])),
        ))
    return sorted(lines, key=lambda l: l.top)


# ---------------------------------------------------------------- field parsing
def _find_state(text: str) -> tuple[str, tuple[int, int]] | None:
    for full, pat in _STATE_PATTERNS:
        m = pat.search(text)
        if m:
            return full, m.span()
    for full, pat in _ABBR_PATTERNS:
        m = pat.search(text)
        if m:
            return full, m.span()
    return None


def _clean_mobile(raw: str) -> str:
    return re.sub(r"\D", "", raw)[-10:]


def parse_text(text: str) -> dict:
    """Pull every recognisable field out of a chunk of text (a table row or a block)."""
    out = {c: "" for c in COLUMNS}
    work = text

    if (m := EMAIL_RE.search(work)):
        out["Email"] = m.group(0).lower()
        work = work[:m.start()] + " " + work[m.end():]
    if (m := MOBILE_RE.search(work)):
        out["Mobile No"] = _clean_mobile(m.group(1))
        work = work[:m.start()] + " " + work[m.end():]
    zips = list(ZIP_RE.finditer(work))
    if zips:
        m = zips[-1]  # the PIN code normally sits at the end of the address
        out["Zip"] = m.group(1)
        work = work[:m.start()] + " " + work[m.end():]
    if (st := _find_state(work)):
        out["State"] = st[0]
        a, b = st[1]
        work = work[:a] + " " + work[b:]

    work = SERIAL_RE.sub("", work.strip(), count=1)
    work = re.sub(r"\s+", " ", work).strip(" ,;|-")
    # What remains: "<Name> <Address...>". Names come first; split on a comma / pipe / tab if present,
    # otherwise take the leading 1-3 capitalised words as the name.
    parts = re.split(r"\s*[|;\t]\s*|\s*,\s*", work, maxsplit=1)
    head = parts[0].split()
    if (len(parts) == 2 and len(head) <= 4 and not re.search(r"\d", parts[0])
            and not any(w.lower().strip(".,") in ADDRESS_CUES for w in head)):
        out["Name"], out["Address"] = parts[0].strip(), parts[1].strip(" ,")
    else:
        words = work.split()
        n = 0
        while (n < len(words) and n < 3 and words[n].lower().strip(".,") not in ADDRESS_CUES
               and re.match(r"^[A-Za-z.'\-]+$", words[n]) and (words[n][0].isupper() or n == 0)):
            n += 1
        # stop the name before an address cue such as "Flat", "Plot", "H.No", numbers
        out["Name"] = " ".join(words[:n]).strip()
        out["Address"] = " ".join(words[n:]).strip(" ,")
    return out


def _parse_labelled(lines: list[str]) -> dict | None:
    """Handle forms such as 'Name: Asha Rao' / 'Email: ...' (one field per line)."""
    key_map = {"name": "Name", "email": "Email", "e-mail": "Email", "email id": "Email", "mobile": "Mobile No",
               "mobile no": "Mobile No", "mobile no.": "Mobile No", "phone": "Mobile No", "contact": "Mobile No",
               "address": "Address", "zip": "Zip", "zip code": "Zip", "pin": "Zip", "pincode": "Zip",
               "pin code": "Zip", "state": "State"}
    rec = {c: "" for c in COLUMNS}
    hits = 0
    last = None
    for ln in lines:
        m = LABEL_RE.match(ln)
        if m:
            col = key_map.get(m.group(1).lower().strip())
            if col:
                rec[col] = (rec[col] + " " + m.group(2)).strip()
                last, hits = col, hits + 1
                continue
        if last == "Address" and ln.strip():  # address wrapped on to the next line
            rec["Address"] += " " + ln.strip()
    if hits < 2:
        return None
    # normalise fields that were typed in free form
    for col, rx, grp in (("Email", EMAIL_RE, 0), ("Mobile No", MOBILE_RE, 1), ("Zip", ZIP_RE, 1)):
        if (m := rx.search(rec[col])):
            rec[col] = m.group(grp).lower() if col == "Email" else re.sub(r"\D", "", m.group(grp))[-10 if col == "Mobile No" else -6:]
    if rec["State"] and (st := _find_state(rec["State"])):
        rec["State"] = st[0]
    return rec


def _field_count(rec: dict) -> int:
    return sum(1 for k in ("Email", "Mobile No", "Zip", "State") if rec[k])


def build_records(lines: list[OCRLine]) -> tuple[pd.DataFrame, str]:
    """Decide between 'table rows' and 'multi-line blocks' layout and build the records."""
    lines = [l for l in lines if len(l.text.strip()) > 1]
    if not lines:
        return pd.DataFrame(columns=COLUMNS + ["Confidence"]), "none"

    texts = [l.text for l in lines]

    # 1) labelled form blocks: split whenever a "Name:" label starts again
    if sum(bool(LABEL_RE.match(t)) for t in texts) >= 2:
        blocks, cur = [], []
        for t in texts:
            if re.match(r"^\s*name\s*[:\-]", t, re.I) and cur:
                blocks.append(cur)
                cur = []
            cur.append(t)
        blocks.append(cur)
        rows = [(r, np.mean([l.conf for l in lines])) for b in blocks if (r := _parse_labelled(b))]
        if rows:
            return _frame(rows), "labelled form"

    # 2) table rows: most lines already hold several fields
    parsed = [parse_text(t) for t in texts]
    rich = sum(_field_count(p) >= 2 for p in parsed)
    if rich >= max(1, 0.5 * len(lines)):
        rows = [(p, l.conf) for p, l in zip(parsed, lines) if _field_count(p) >= 1]
        return _frame(rows), "table rows (one record per line)"

    # 3) free-text blocks: start a new record on a big vertical gap or when a field repeats
    blocks, cur, last_bottom = [], [], None
    med_h = float(np.median([l.height for l in lines]))
    for l in lines:
        gap = (l.top - last_bottom) if last_bottom is not None else 0
        if cur and gap > 1.2 * med_h:
            blocks.append(cur)
            cur = []
        if cur:
            have = parse_text(" ".join(x.text for x in cur))
            new = parse_text(l.text)
            if any(have[k] and new[k] for k in ("Email", "Mobile No", "Zip")):
                blocks.append(cur)
                cur = []
        cur.append(l)
        last_bottom = l.top + l.height
    if cur:
        blocks.append(cur)
    rows = [(parse_text(" ".join(x.text for x in b)), np.mean([x.conf for x in b])) for b in blocks]
    rows = [(r, c) for r, c in rows if _field_count(r) >= 1]
    return _frame(rows), "text blocks (grouped by spacing)"


def _frame(rows: list[tuple[dict, float]]) -> pd.DataFrame:
    df = pd.DataFrame([r for r, _ in rows], columns=COLUMNS)
    df["Confidence"] = [round(float(c), 1) for _, c in rows]
    return df


# ---------------------------------------------------------------- validation
def validate(df: pd.DataFrame, low_conf: float = 70.0) -> pd.DataFrame:
    """Return a boolean frame (same shape as the data columns) marking cells that need a human look."""
    bad = pd.DataFrame(False, index=df.index, columns=COLUMNS)
    for i, r in df.iterrows():
        bad.at[i, "Name"] = not r["Name"]
        bad.at[i, "Email"] = not r["Email"] or not EMAIL_RE.fullmatch(r["Email"])
        bad.at[i, "Mobile No"] = not re.fullmatch(r"[6-9]\d{9}", str(r["Mobile No"]))
        bad.at[i, "Zip"] = not re.fullmatch(r"[1-9]\d{5}", str(r["Zip"]))
        bad.at[i, "State"] = not r["State"]
        bad.at[i, "Address"] = not r["Address"]
        if r.get("Confidence", 100) < low_conf:
            bad.loc[i, :] = True
    return bad


# ---------------------------------------------------------------- Excel export
def to_excel_bytes(df: pd.DataFrame, flags: pd.DataFrame | None = None) -> bytes:
    """Write the records to .xlsx. Text-typed cells keep leading zeros; flagged cells are highlighted."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Extracted Data"
    head_fill = PatternFill("solid", fgColor="1F4E78")
    warn_fill = PatternFill("solid", fgColor="FFF2CC")
    for j, col in enumerate(COLUMNS, 1):
        c = ws.cell(row=1, column=j, value=col)
        c.font, c.fill = Font(name="Arial", bold=True, color="FFFFFF"), head_fill
        c.alignment = Alignment(horizontal="center")
    for i, (idx, row) in enumerate(df.iterrows(), 2):
        for j, col in enumerate(COLUMNS, 1):
            c = ws.cell(row=i, column=j, value=str(row[col]))
            c.number_format = "@"  # store as text: keeps leading zeros in mobile / zip
            c.font = Font(name="Arial")
            if flags is not None and bool(flags.at[idx, col]):
                c.fill = warn_fill
                c.comment = Comment("Needs review (missing, malformed or low OCR confidence)", "Image-to-Excel")
    widths = {"Name": 24, "Email": 32, "Mobile No": 16, "Address": 48, "Zip": 10, "State": 20}
    for j, col in enumerate(COLUMNS, 1):
        ws.column_dimensions[get_column_letter(j)].width = widths[col]
    ws.freeze_panes = "A2"
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------- one-call helper
def process_image(pil_img: Image.Image, lang: str = "eng", psm: int = 6, preprocess_on: bool = True):
    arr = preprocess(pil_img) if preprocess_on else np.array(pil_img.convert("L"))
    lines = ocr_lines(arr, lang=lang, psm=psm)
    df, layout = build_records(lines)
    return df, layout, "\n".join(l.text for l in lines)
