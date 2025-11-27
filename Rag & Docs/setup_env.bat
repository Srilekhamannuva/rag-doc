@echo off
python -m venv venv
call venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
echo Done. To activate the venv later: venv\Scripts\activate
pause
