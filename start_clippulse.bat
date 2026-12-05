@echo off
cd /d "%~dp0"
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -m streamlit run "%~dp0app.py" --server.port=8501 %*
) else (
    streamlit run "%~dp0app.py" --server.port=8501 %*
)
