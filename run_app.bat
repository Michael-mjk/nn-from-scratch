@echo off
REM Windows launcher: creates a virtual environment on first run, installs packages, starts the app.
if not exist .venv (
    python -m venv .venv
    call .venv\Scripts\activate
    pip install -r requirements.txt
) else (
    call .venv\Scripts\activate
)
streamlit run app.py
