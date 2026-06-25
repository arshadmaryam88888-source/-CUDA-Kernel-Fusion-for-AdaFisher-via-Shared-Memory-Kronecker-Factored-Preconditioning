@echo off
cd /d "%~dp0.."
set MODE=%1
if "%MODE%"=="" set MODE=all
echo ===== C-KFA ^| Tiny ImageNet ^| mode=%MODE% ^| epochs=100 =====
python src\train.py --dataset TINYIMAGENET --mode %MODE% --epochs 100
