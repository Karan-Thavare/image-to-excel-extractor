@echo off
cd /d C:\image_to_excel
call venv\Scripts\activate
streamlit run app.py
pause