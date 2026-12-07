@echo off
setlocal EnableExtensions
REM =====================================================================
REM  run_fast_engine_overnight.bat
REM  Validates the FAST compiled CPU EM engine (no GPU) on the full model
REM  against the results in OUTPUT_MF: every beam file twice.
REM  -> VALIDATION_fast_<date>\report.md      (about 3 hours)
REM
REM  It never competes with another test: if a run of this copy is still
REM  going (e.g. run_full_model_test.bat), it waits until that one is
REM  finished, checking every 2 minutes, then starts.
REM  The original folder is only read, never written.
REM =====================================================================

REM ---- Settings: edit these lines if needed ----------------------------
set "ORIGINAL=D:\scharfm1\Documents\Giulio\4 - Exit Scraper\BeamOnTarget-main\BeamOnTarget-main"
set "CONFIG_NAME=ES_CONFIG_MF_WITH_REACTION.json"
set "REF_DIR=%ORIGINAL%\OUTPUT_MF"
REM This file validates the fast CPU EM engine only (no step study).
set "ENGINE=fast"
set "STEP_STUDY=0"
REM Particles per beamlet for the step study (empty = as in the config).
set "STUDY_PARTICLES="
REM 1 = run below normal priority, so other simulations are not slowed.
set "LOW_PRIORITY=1"
REM -----------------------------------------------------------------------

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
if exist "%ROOT%\src\beamontarget" goto :root_found
pushd "%ROOT%\..\.."
set "ROOT=%CD%"
popd
:root_found
if not exist "%ROOT%\src\beamontarget" goto :not_a_copy
if not exist "%ROOT%\install.bat" goto :not_a_copy
if /I "%ROOT%"=="%ORIGINAL%" goto :is_original
cd /d "%ROOT%"

REM ---- Wait for any other run of this copy to finish ---------------------
echo.
echo === Checking that no other test of this copy is running...
:wait_other
call :other_running
if errorlevel 1 goto :someone_running
REM Free once: check again a minute later (a test may be between two steps).
timeout /t 60 /nobreak >nul
call :other_running
if errorlevel 1 goto :someone_running
goto :free
:someone_running
echo     %TIME:~0,5%  another test of this copy is still running; checking again in 2 minutes...
timeout /t 120 /nobreak >nul
goto :wait_other
:free
echo     Free: starting.

set "PY=%ROOT%\venv\Scripts\python.exe"
set "CONFIG=CONFIGURATION\%CONFIG_NAME%"
echo.
echo === BeamOnTarget full-model test, FAST CPU EM engine, in: %ROOT%
echo.

REM ---- 1. Own environment ------------------------------------------------
echo [1/7] Python environment
if not exist "%PY%" goto :install_venv
call :code_is_here
if not errorlevel 1 goto :venv_ok
echo       The venv here belongs to another install. Renaming it to venv_copied and installing a new one.
if exist "%ROOT%\venv_copied" goto :venv_copied_exists
ren "%ROOT%\venv" venv_copied
if errorlevel 1 goto :venv_in_use
:install_venv
echo       Installing a new environment for this copy (a few minutes)...
call "%ROOT%\install.bat"
if not exist "%PY%" goto :install_failed
call :code_is_here
if errorlevel 1 goto :still_wrong_code
:venv_ok
echo       OK

REM ---- 2. New code ---------------------------------------------------------
echo [2/7] New code
call :code_is_new
if not errorlevel 1 goto :code_ok
set "ZIP="
if exist "%ROOT%\BeamOnTarget_update_v6.zip" set "ZIP=%ROOT%\BeamOnTarget_update_v6.zip"
if not defined ZIP if exist "%USERPROFILE%\Downloads\BeamOnTarget_update_v6.zip" set "ZIP=%USERPROFILE%\Downloads\BeamOnTarget_update_v6.zip"
if not defined ZIP goto :no_zip
echo       Extracting %ZIP%
powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -LiteralPath '%ZIP%' -DestinationPath '%ROOT%' -Force"
call :code_is_new
if errorlevel 1 goto :extract_failed
:code_ok
echo       OK: GPU EM engine, fast EM engine and step-study tool present.

REM ---- 3. Packages ---------------------------------------------------------
echo [3/7] warp-lang and numba
"%PY%" -c "import warp, numba" >nul 2>&1
if not errorlevel 1 goto :packages_ok
"%PY%" -m pip install warp-lang numba
if errorlevel 1 goto :pip_failed
:packages_ok
echo       OK

REM ---- 4. Checks -----------------------------------------------------------
echo [4/7] Checks
"%PY%" -c "import sys; from beamontarget.engine import engine_gpu, em_fast; ok, d = engine_gpu.gpu_status(); okf, df = em_fast.status(); print('      GPU  :', d); print('      Numba:', df); need = okf if sys.argv[1] == 'fast' else ok; raise SystemExit(0 if need else 4)" %ENGINE%
if errorlevel 1 goto :engines_missing

REM ---- 5. Inputs from the original -------------------------------------------
echo [5/7] Configuration and inputs
if not exist "%ORIGINAL%\CONFIGURATION\%CONFIG_NAME%" goto :no_config
if not exist "%REF_DIR%" goto :no_refdir
if not exist "%ROOT%\CONFIGURATION" mkdir "%ROOT%\CONFIGURATION"
if exist "%ROOT%\%CONFIG%" if not exist "%ROOT%\%CONFIG%.before_sync" copy /Y "%ROOT%\%CONFIG%" "%ROOT%\%CONFIG%.before_sync" >nul
copy /Y "%ORIGINAL%\CONFIGURATION\%CONFIG_NAME%" "%ROOT%\%CONFIG%" >nul
if errorlevel 1 goto :copy_failed
echo       Configuration copied from the original (the one that made OUTPUT_MF).
if exist "%ROOT%\DENSITY" goto :density_ok
if not exist "%ORIGINAL%\DENSITY" goto :density_ok
robocopy "%ORIGINAL%\DENSITY" "%ROOT%\DENSITY" /E /NFL /NDL /NJH /NJS /NP >nul
echo       DENSITY folder copied from the original.
:density_ok
echo       Reference results: %REF_DIR%

for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "STAMP=%%i"
set "OUT=%ROOT%\VALIDATION_%ENGINE%_%STAMP%"
set "STUDY=%ROOT%\EM_STEP_STUDY_%STAMP%"
set "DRY=%TEMP%\bot_dryrun_%STAMP%.txt"
"%PY%" tools\gpu_validation\validate_gpu.py --dry-run --only-with-ref --em-engine %ENGINE% --ref-dir "%REF_DIR%" "%CONFIG%" > "%DRY%" 2>&1
type "%DRY%"
findstr /C:"MISSING" "%DRY%" >nul
if not errorlevel 1 goto :missing_refs
findstr /C:"Traceback" /C:"cannot read config" "%DRY%" >nul
if not errorlevel 1 goto :dry_failed

set "PRIO="
if "%LOW_PRIORITY%"=="1" set "PRIO=/BELOWNORMAL"

REM ---- 6. Validation ---------------------------------------------------------
echo.
echo [6/7] Validation: every beam file with a result in OUTPUT_MF, twice on the %ENGINE% EM engine, compared with OUTPUT_MF
echo       Results: %OUT%
start "" /B /WAIT %PRIO% "%PY%" tools\gpu_validation\validate_gpu.py --only-with-ref --em-engine %ENGINE% --ref-dir "%REF_DIR%" --out "%OUT%" "%CONFIG%"
if not exist "%OUT%\report.md" goto :no_report
start "" notepad "%OUT%\report.md"

REM ---- 7. Step study -----------------------------------------------------------
if not "%STEP_STUDY%"=="1" goto :done
echo.
echo [7/7] Step study on one beam file (5 runs; the 2 reference runs use 4x more steps)
echo       Results: %STUDY%
set "SARGS="
if defined STUDY_PARTICLES set "SARGS=--particles %STUDY_PARTICLES%"
start "" /B /WAIT %PRIO% "%PY%" tools\gpu_validation\em_step_study.py "%CONFIG%" --engine gpu --out "%STUDY%" %SARGS%
if not exist "%STUDY%\report.md" goto :no_study
start "" notepad "%STUDY%\report.md"

:done
echo.
echo === Done.
echo     Validation : %OUT%\report.md
if "%STEP_STUDY%"=="1" echo     Step study : %STUDY%\report.md
echo     Send both report.md files to Claude.
goto :end

REM ---- helpers / errors --------------------------------------------------------
:other_running
REM errorlevel 1 when a Python process started from this copy is running.
powershell -NoProfile -Command "$r = $env:ROOT.ToLower(); $p = Get-CimInstance Win32_Process -Filter 'Name=''python.exe''' | Where-Object { $_.CommandLine -and $_.CommandLine.ToLower().Contains($r) }; if ($p) { exit 1 } else { exit 0 }"
exit /b %errorlevel%
:code_is_here
"%PY%" -c "import os, sys, beamontarget; p = os.path.normcase(os.path.abspath(beamontarget.__file__)); r = os.path.normcase(os.path.join(os.path.abspath(sys.argv[1]), 'src')); raise SystemExit(0 if p.startswith(r) else 3)" "%ROOT%" >nul 2>&1
exit /b %errorlevel%
:code_is_new
if not exist "%ROOT%\src\beamontarget\engine\em_gpu.py" exit /b 1
if not exist "%ROOT%\tools\gpu_validation\em_step_study.py" exit /b 1
findstr /C:"--ref-dir" "%ROOT%\tools\gpu_validation\validate_gpu.py" >nul 2>&1
exit /b %errorlevel%

:not_a_copy
echo ERROR: put this file in your BeamOnTarget copy (the folder with src and install.bat).
goto :fail
:is_original
echo ERROR: this is the ORIGINAL install. Run this from the copy only.
goto :fail
:venv_copied_exists
echo ERROR: both venv and venv_copied exist here. Delete venv_copied, then run again.
goto :fail
:venv_in_use
echo ERROR: could not rename the venv folder: a program is using it. Close it and run again.
goto :fail
:install_failed
echo ERROR: install.bat did not create venv. Read its messages above.
goto :fail
:still_wrong_code
echo ERROR: the new environment still does not use this folder's code. Send Claude this window's text.
goto :fail
:no_zip
echo ERROR: BeamOnTarget_update_v6.zip not found. Put it in %ROOT% or in your Downloads folder.
goto :fail
:extract_failed
echo ERROR: extracting the zip did not add the new files.
goto :fail
:pip_failed
echo ERROR: pip could not install warp-lang / numba. Read its messages above.
goto :fail
:engines_missing
echo ERROR: the %ENGINE% engine is not usable (see the two lines above).
goto :fail
:no_config
echo ERROR: %ORIGINAL%\CONFIGURATION\%CONFIG_NAME% not found. Check CONFIG_NAME at the top of this file.
goto :fail
:no_refdir
echo ERROR: %REF_DIR% not found. Check REF_DIR at the top of this file.
goto :fail
:copy_failed
echo ERROR: could not copy the configuration from the original.
goto :fail
:missing_refs
echo.
echo STOPPED: no beam file of the configuration has a result folder in %REF_DIR%. Nothing was run.
echo          Check REF_DIR and CONFIG_NAME at the top of this file.
goto :fail
:dry_failed
echo STOPPED: the dry run failed (see above). Nothing was run. Send Claude this window's text.
goto :fail
:no_report
echo ERROR: no validation report was written. Read the messages above.
goto :fail
:no_study
echo ERROR: no step-study report was written. Read the messages above.
goto :fail

:fail
echo.
pause
exit /b 1
:end
echo.
pause
exit /b 0
