"""Streamlit UI:  streamlit run app.py"""
import pandas as pd
import streamlit as st
from PIL import Image

from extractor import COLUMNS, process_image, to_excel_bytes, validate

st.set_page_config(page_title="Image to Excel", page_icon="📄", layout="wide")
st.title("📄 Image → Excel Data Extractor")
st.caption("Upload images of records (name, email, mobile, address, zip, state). "
           "Review the extracted table, fix anything highlighted, then download the Excel file.")

with st.sidebar:
    st.header("Settings")
    lang = st.text_input("OCR language code(s)", "eng", help="e.g. eng, hin, mar, eng+hin (language packs must be installed)")
    psm = st.selectbox("Layout mode (Tesseract PSM)", [6, 4, 3, 11], index=0,
                       format_func=lambda v: {6: "6 - uniform block / table (default)", 4: "4 - single column of variable sizes",
                                              3: "3 - fully automatic", 11: "11 - sparse text"}[v])
    pre = st.checkbox("Pre-process image (denoise, threshold, deskew)", value=True)
    low_conf = st.slider("Flag rows with OCR confidence below", 0, 100, 70)

files = st.file_uploader("Upload one or more images", type=["png", "jpg", "jpeg", "webp", "bmp", "tiff"],
                         accept_multiple_files=True)

if files:
    frames, raw_texts = [], {}
    for f in files:
        img = Image.open(f)
        with st.spinner(f"Reading {f.name} ..."):
            df, layout, raw = process_image(img, lang=lang, psm=psm, preprocess_on=pre)
        df.insert(0, "Source", f.name)
        frames.append(df)
        raw_texts[f.name] = (layout, raw)

    data = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["Source"] + COLUMNS)
    st.subheader(f"Extracted {len(data)} record(s)")
    for name, (layout, _) in raw_texts.items():
        st.caption(f"• {name}: detected layout → {layout}")

    if data.empty:
        st.warning("No records recognised. Try another layout mode, turn pre-processing off, or check the raw OCR text below.")
    else:
        flags = validate(data, low_conf)
        n_flag = int(flags.any(axis=1).sum())
        if n_flag:
            st.info(f"{n_flag} row(s) contain missing / malformed / low-confidence fields. Edit them in the table below.")
        edited = st.data_editor(data[["Source"] + COLUMNS + ["Confidence"]], num_rows="dynamic",
                                use_container_width=True, key="editor")
        final = edited.reset_index(drop=True)
        final_flags = validate(final.assign(Confidence=final["Confidence"].fillna(100)), low_conf)
        st.download_button("⬇️ Download Excel", data=to_excel_bytes(final[COLUMNS].fillna(""), final_flags),
                           file_name="extracted_data.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")

    with st.expander("Raw OCR text (for debugging)"):
        for name, (_, raw) in raw_texts.items():
            st.markdown(f"**{name}**")
            st.code(raw or "(nothing detected)")
else:
    st.info("👆 Upload an image to begin.")
