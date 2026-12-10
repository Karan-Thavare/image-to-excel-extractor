# Image → Excel Data Extractor

![Demo](screenshots/demo.png)

Upload an image of records -> OCR -> fields detected -> Excel with columns
**Name | Email | Mobile No | Address | Zip | State**.

## Setup
1. Install Tesseract OCR
   - Windows: https://github.com/UB-Mannheim/tesseract/wiki (then add it to PATH, or set
     `pytesseract.pytesseract.tesseract_cmd` in extractor.py)
   - Ubuntu: `sudo apt install tesseract-ocr tesseract-ocr-hin tesseract-ocr-mar`
   - macOS: `brew install tesseract`
2. `pip install -r requirements.txt`
3. `streamlit run app.py`

(`packages.txt` is for Streamlit Community Cloud deployment.)

## How it works
- `extractor.preprocess`  : grayscale, upscale, denoise, adaptive threshold, deskew
- `extractor.ocr_lines`   : Tesseract word boxes grouped into lines with confidence
- `extractor.build_records`: auto-detects layout (labelled form / table rows / text blocks)
- `extractor.parse_text`  : regex for email, 10-digit Indian mobile, 6-digit PIN; state lookup; name/address split
- `extractor.validate`    : flags missing, malformed or low-confidence cells (yellow in Excel)
- `extractor.to_excel_bytes`: writes .xlsx with all values stored as text (keeps leading zeros)

## Tips / limits
- OCR is never 100% accurate: always review highlighted cells in the editable table.
- Best results: sharp, straight, high-resolution images. Try PSM 4 or 3 for unusual layouts.
- Hindi/Marathi text: set language to `hin`, `mar` or `eng+hin`.
- The name/address split is heuristic (name = first 1-3 capitalised words). Adjust `ADDRESS_CUES`
  or the parser in `extractor.py` to match your data's exact format.
- For hard layouts (bordered tables, handwriting) swap `ocr_lines` for Google Vision or AWS Textract.
