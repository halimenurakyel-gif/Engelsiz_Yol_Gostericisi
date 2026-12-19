@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" yolo
echo Saha test kumesi olculuyor (2-3 dakika)...
python 06_kod\saha_test_degerlendir.py > 08_sonuclar\saha_test_log.txt 2>&1
type 08_sonuclar\saha_test\ozet.txt
echo.
echo BITTI.
pause
