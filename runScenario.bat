@echo off
setlocal

REM --- Racine & Python ---
set ROOT=%~dp0
set PYEXE=%ROOT%python\.venv\Scripts\python.exe
if not exist "%PYEXE%" (
  echo [WARN] venv introuvable, utilisation de "python" systeme.
  set PYEXE=python
)

REM --- Classpath (ajoute tes JARs dans lib\) ---
set CP=bin;lib/*;resources

REM --- Copier les .properties vers bin (au cas ou) ---
if not exist "%ROOT%bin" mkdir "%ROOT%bin"
if exist "%ROOT%resources\config.properties"  copy /Y "%ROOT%resources\config.properties"  "%ROOT%bin\" >nul
if exist "%ROOT%resources\scenario.properties" copy /Y "%ROOT%resources\scenario.properties" "%ROOT%bin\" >nul

REM --- Compilation Java (packages org.cec.moo) ---
for %%F in ("%ROOT%src\org\cec\moo\*.java") do (
  javac -cp "%CP%" -d "%ROOT%bin" "%%~fF"
)

REM --- 1) Lancer le scenario Java pour generer python\state.json ---
echo.
echo === Etape 1/2 : Generation de python\state.json par ScenarioNSGA3 ===
java -cp "%CP%" org.cec.moo.ScenarioNSGA3
if errorlevel 1 (
  echo [ERR] Echec ScenarioNSGA3. Verifie les JARs et la config.
  pause
  exit /b 1
)

REM --- 2) Lancer l'optimiseur Python avec dump du Pareto ---
echo.
echo === Etape 2/2 : Optimiseur NSGA-III (pymoo) ===
cd /d "%ROOT%python"
if not exist "state.json" (
  echo [ERR] python\state.json introuvable apres ScenarioNSGA3.
  pause
  exit /b 2
)

"%PYEXE%" optimizer.py ^
  --state state.json ^
  --out mapping.json ^
  --gens 50 ^
  --pop 80 ^
  --seed 42 ^
  --dump_pareto pareto.json

echo.
echo [DONE] mapping.json et pareto.json disponibles dans python\
pause
