@echo off
python -m venv %1
call %1\Scripts\activate
pip install -r requirements.txt