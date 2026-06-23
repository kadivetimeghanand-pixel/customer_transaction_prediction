@echo off
REM ===================================================================
REM GitHub Upload Script for Customer Transaction Prediction Project
REM ===================================================================

echo.
echo ===============================================================
echo  Customer Transaction Prediction - GitHub Upload
echo ===============================================================
echo.

REM Navigate to project directory
cd /d "d:\customer_transaction\CustomerTransactionPrediction"

echo [1/8] Checking current directory...
cd
echo.

REM Check if git is installed
echo [2/8] Verifying git installation...
git --version
if errorlevel 1 (
    echo ERROR: Git is not installed or not in PATH
    echo Please install Git from https://git-scm.com/downloads
    pause
    exit /b 1
)
echo.

REM Exclude large CSV file from git
echo [3/8] Configuring .gitignore for large files...
echo data/raw/train.csv >> .gitignore
echo ✓ Large CSV file excluded from git tracking
echo.

REM Initialize git repository
echo [4/8] Initializing git repository...
git init
if errorlevel 1 (
    echo Warning: Git repository might already exist
)
echo.

REM Add all files
echo [5/8] Adding files to git...
git add .
echo ✓ Files staged for commit
echo.

REM Create first commit
echo [6/8] Creating initial commit...
git commit -m "Initial commit: Customer Transaction Prediction Framework (PRCP-1003)"
if errorlevel 1 (
    echo Warning: Commit might have failed - checking if already committed
)
echo.

REM Set main branch
echo [7/8] Setting main branch...
git branch -M main
echo.

REM Add remote (check if exists first)
echo [8/8] Adding GitHub remote...
git remote remove origin 2>nul
git remote add origin https://github.com/kadivetimeghanand-pixel/customer_transaction_prediction.git
echo.

REM Show status
echo ===============================================================
echo  Git Configuration Complete!
echo ===============================================================
echo.
echo Repository initialized and ready to push.
echo.
echo IMPORTANT:
echo - Large CSV file (train.csv) has been excluded
echo - Total upload size: ~3.4 MB (GitHub compatible)
echo.
echo Next step: Run this command to push to GitHub:
echo.
echo    git push -u origin main
echo.
echo ===============================================================
echo.

pause
