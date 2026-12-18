@echo off
cd /d "%~dp0"
echo Starting Smart Water Analysis Chatbot on http://localhost:3000 ...
start "" /B cmd /c "node server.js >> server.log 2>&1"
timeout /t 2 /nobreak >nul
start "" "http://localhost:3000"
