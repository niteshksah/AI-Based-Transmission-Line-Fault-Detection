@echo off
cd /d "%~dp0"
echo Opening the Streamlit dashboard in your browser...
python -m streamlit run dashboard.py
pause
