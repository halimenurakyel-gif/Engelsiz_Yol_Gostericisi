@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" yolo
if not exist 08_sonuclar mkdir 08_sonuclar
echo [1/2] Engel veri seti hazirlaniyor (birkac dakika)...
python 06_kod\engel_veri_birlestir.py --cikti 00_hazir_veri\engel --kaynak obstacle="%USERPROFILE%\Downloads\Obstacle_yolo928.v1-v1.yolov11.zip" --kaynak mendeley="%USERPROFILE%\Downloads\Obstacles Avoidance Assistance for Visually Impair.zip" > 08_sonuclar\engel_hazirla_log.txt 2>&1
if errorlevel 1 goto hata
echo [2/2] Engel modeli egitiliyor (1-3 saat surebilir, bilgisayari kapatma)...
python 06_kod\egit.py --veri 00_hazir_veri\engel --model yolo11n.pt --ad engel_y11n --epochs 50 > 08_sonuclar\engel_egitim_log.txt 2>&1
if errorlevel 1 goto hata
echo.
echo BITTI. Sonuclar: 08_sonuclar\engel_y11n
pause
exit /b
:hata
echo.
echo HATA OLUSTU. 08_sonuclar klasorundeki log dosyasina bakin.
pause
