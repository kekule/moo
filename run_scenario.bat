@echo off
REM === Configuration du classpath ===

set CP=bin;lib/*;resources
if not exist bin mkdir bin
copy /Y resources\config.properties bin\ >nul
copy /Y resources\scenario.properties bin\ >nul

REM === Compilation ===
javac -cp "%CP%" -d bin src/org/cec/moo/OptimizerBridge.java
javac -cp "%CP%" -d bin src/org/cec/moo/ScenarioNSGA3.java

REM === Exécution ===
java -cp "%CP%" org.cec.moo.ScenarioNSGA3

pause
