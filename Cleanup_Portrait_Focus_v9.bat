@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
title Portrait Focus v9 - Safe folder cleanup
echo Close Portrait Focus and its launcher before continuing.
echo This moves only named optional files into a new local archive.
echo No photos, models, Python environment or learning data are deleted.
echo Existing build, dist and __pycache__ directories are left untouched.
echo.
if not exist "Run.bat" (echo Missing required item: Run.bat & goto wrongfolder)
if not exist "portrait_focus.py" (echo Missing required item: portrait_focus.py & goto wrongfolder)
if not exist "focus_engine.py" (echo Missing required item: focus_engine.py & goto wrongfolder)
if not exist "edge_metrics.py" (echo Missing required item: edge_metrics.py & goto wrongfolder)
if not exist "quality_policy.py" (echo Missing required item: quality_policy.py & goto wrongfolder)
if not exist "local_vision.py" (echo Missing required item: local_vision.py & goto wrongfolder)
if not exist "pro_features.py" (echo Missing required item: pro_features.py & goto wrongfolder)
if not exist "bootstrap.py" (echo Missing required item: bootstrap.py & goto wrongfolder)
if not exist "requirements.txt" (echo Missing required item: requirements.txt & goto wrongfolder)
if not exist "setup_models.py" (echo Missing required item: setup_models.py & goto wrongfolder)
if not exist "models" (echo Missing required item: models & goto wrongfolder)
if not exist ".venv" (echo Missing required item: .venv & goto wrongfolder)
choice /C YN /N /M "Archive optional files now? [Y/N] "
if errorlevel 2 exit /b 0
:newarchive
set "DEST=_archive\cleanup_%RANDOM%_%RANDOM%"
if exist "%DEST%" goto newarchive
mkdir "%DEST%" || goto wrongfolder
set "FAILED=0"
set "MOVED=0"
call :archive "regression_blur_examples.json"
call :archive "replay_quality.py"
call :archive "test_focus_v9.py"
call :archive "Build_Standalone_EXE.bat"
call :archive "README_v7_legacy.md"
call :archive "test_quality_v84.py"
call :archive "REPLAY_21_PHOTOS.csv"
call :archive "test_quality_v83.py"
call :archive "Collect_PC_Specs.bat"
call :archive "Install_CPU.bat"
call :archive "Install_GPU.bat"
call :archive "Run_Tests.bat"
call :archive "test_quality_v82.py"
call :archive "test_quality_v81.py"
call :archive "check_setup.py"
call :archive "PC_Diagnostics.ps1"
call :archive "test_core.py"
call :archive "test_event.py"
call :archive "test_export.py"
call :archive "test_pro.py"
call :archive "test_scene_v72.py"
call :archive "test_v5.py"
call :archive "test_v6.py"
call :archive "test_vision_v8.py"
call :archive "replay_v6.py"
call :archive "PC_Specs.txt"
call :archive "replay_csv.py"
call :archive "ollama_local.log"
call :archive "PATCH_README.txt"
call :archive "PATCH_TEST_RESULTS.txt"
call :archive "test_report_patch.py"
call :archive "PortraitFocus_v7.spec"
call :archive "README_FIRST.txt"
call :archive "REPLAY_35_PHOTOS.csv"
call :archive "REPLAY_59_PHOTOS.csv"
call :archive "TEST_RESULTS.txt"
echo.
echo Moved %MOVED% optional files. Failed: %FAILED%.
echo Archive: "%CD%\%DEST%"
echo To restore optional tools, copy their files back to this folder.
echo Start Portrait Focus using Run.bat as usual.
pause
if not "%FAILED%"=="0" exit /b 1
exit /b 0
:archive
if not exist "%~1" exit /b 0
if exist "%~1\NUL" exit /b 0
if exist "%DEST%\%~1" (set /a FAILED+=1 >nul & exit /b 0)
move /-Y "%~1" "%DEST%\%~1" >nul
if errorlevel 1 (
  echo Could not move: %~1
  set /a FAILED+=1 >nul
) else (
  set /a MOVED+=1 >nul
)
exit /b 0
:wrongfolder
echo Cleanup stopped. Put this file in the existing Portrait Focus v9 folder.
pause
exit /b 1
