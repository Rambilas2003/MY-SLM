@echo off
echo Find your PC's Wi-Fi IPv4 address below, then open:
echo   http://YOUR-IP:8000
echo on your Android phone (same Wi-Fi).
echo.
ipconfig | findstr /i "IPv4"
echo.
pause
