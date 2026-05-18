@echo off
chcp 437 >nul 2>&1
title IRIS - AI Vision Pipeline
color 0C

echo.
echo  ============================================================
echo  ::                                                        ::
echo  ::           IRIS  -  AI Vision Pipeline                  ::
echo  ::                                                        ::
echo  ::     YOLO26  +  SCRFD  +  ArcFace  +  RTX 5050         ::
echo  ::     Offline Mode  -  Continuous Learning               ::
echo  ::                                                        ::
echo  ============================================================
echo.

:: -----------------------------------------------
:: 1. Sync latest code from Windows to WSL
:: -----------------------------------------------
echo  [1/4] Syncing code to WSL...
wsl bash -c "cp /mnt/c/Users/aakas/Documents/Agent/vision_pipeline/api_server.py /home/aakash/AI_Lab/Project/Iris/vision_pipeline/ && cp /mnt/c/Users/aakas/Documents/Agent/vision_pipeline/src/*.py /home/aakash/AI_Lab/Project/Iris/vision_pipeline/src/ 2>/dev/null; echo '       Done.'"

:: -----------------------------------------------
:: 2. Start the FastAPI backend (port 8000)
:: -----------------------------------------------
echo  [2/4] Starting IRIS backend API (port 8000)...
start "IRIS Backend" /min wsl bash -c "source ~/ml_blackwell/bin/activate && cd /home/aakash/AI_Lab/Project/Iris/vision_pipeline && YOLO_OFFLINE=1 python api_server.py"

:: -----------------------------------------------
:: 3. Start the React frontend (port 8080)
:: -----------------------------------------------
echo  [3/4] Starting IRIS frontend (port 8080)...
start "IRIS Frontend" /min cmd /c "cd /d c:\Users\aakas\Documents\Agent\vision_pipeline\Frontend && npm run dev"

:: -----------------------------------------------
:: 4. Wait for servers, then open browser
:: -----------------------------------------------
echo  [4/4] Waiting for servers to start...
timeout /t 12 /nobreak >nul
start "" http://localhost:8080

echo.
echo  ============================================================
echo  ::                                                        ::
echo  ::   IRIS is running!                                     ::
echo  ::                                                        ::
echo  ::   Frontend :  http://localhost:8080                     ::
echo  ::   Backend  :  http://localhost:8000                     ::
echo  ::                                                        ::
echo  ============================================================
echo.
echo  Press any key to STOP all servers...
pause >nul

:: Cleanup - kill both servers
echo.
echo  Shutting down IRIS...
taskkill /FI "WINDOWTITLE eq IRIS Backend*" /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq IRIS Frontend*" /F >nul 2>&1
wsl bash -c "pkill -f api_server.py 2>/dev/null"
echo  Done. Goodbye!
timeout /t 2 >nul
