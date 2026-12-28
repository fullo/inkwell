@echo off
set TMP=F:\Claude-Data\F--GitHub-Inference\nano\tmp
set TEMP=%TMP%
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d F:\Claude-Data\F--GitHub-Inference\nano\tools
set L=F:\Claude-Data\F--GitHub-Inference\nano\llama.cpp
cl /nologo /O2 /EHsc /std:c++17 /I%L%\include /I%L%\ggml\include dump.cpp /Fe:%L%\build\bin\nano-dump.exe /link %L%\build\src\llama.lib %L%\build\ggml\src\ggml.lib %L%\build\ggml\src\ggml-base.lib
