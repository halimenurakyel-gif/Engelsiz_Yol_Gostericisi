@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" yolo
echo Telefon modelleri hazirlaniyor (1-2 dakika)...
python 06_kod\telefon_modelleri.py > 08_sonuclar\telefon_modelleri_log.txt 2>&1
type 08_sonuclar\telefon_modelleri_log.txt
echo.
echo BITTI.
pause
