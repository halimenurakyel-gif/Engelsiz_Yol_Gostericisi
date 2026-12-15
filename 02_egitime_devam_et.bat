@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" yolo
echo [1/2] Egitim kaldigi turdan devam ediyor (bilgisayari kapatma)...
python 06_kod\egitime_devam.py --ad engel_y11n > 08_sonuclar\engel_egitim_devam_log.txt 2>&1
echo [2/2] En iyi model test bolumunde olculuyor...
python 06_kod\degerlendir.py --ad engel_y11n --veri 00_hazir_veri\engel > 08_sonuclar\engel_test_log.txt 2>&1
echo.
echo BITTI. Sonuclar: 08_sonuclar\engel_y11n (ozet.csv, sinif_basari.csv)
pause
