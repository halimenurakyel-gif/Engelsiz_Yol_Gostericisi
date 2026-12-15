@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" yolo
echo Saha denemesi calisiyor (5-10 dakika), pencereyi kapatma...
python 06_kod\saha_tahmin.py > 08_sonuclar\saha_tahmin_log.txt 2>&1
echo.
echo BITTI. Sonuclar: 08_sonuclar\saha_tahmin
pause
