@echo off
REM =====================================================================
REM  run_fast_engine_overnight.bat
REM  Same as run_full_model_test.bat, but validates the FAST CPU EM engine
REM  (compiled, no GPU) against OUTPUT_MF, and skips the step study.
REM  2 scenarios x 2 runs on the CPU: a few hours. Double-click it.
REM =====================================================================
set "ENGINE=fast"
set "STEP_STUDY=0"
call "%~dp0run_full_model_test.bat"
