@echo off
cd /d "%~dp0.."
set MODE=%1
if "%MODE%"=="" set MODE=all
echo ===== C-KFA ^| CIFAR-10 ^| mode=%MODE% ^| epochs=200 =====
python src\train.py --dataset CIFAR10 --mode %MODE% --epochs 200
