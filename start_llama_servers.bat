@echo off
REM Edit these two paths if your model folder is different.
set MODEL_DIR=C:\Users\pushp\Desktop\model
set LLAMA_BIN=%MODEL_DIR%\llama-b9606-bin-win-cpu-x64

REM ---- Chat / generation model (port 8080) ----
REM Swap the -m path for whichever qwen model you want to answer with.
start "chat-server" "%LLAMA_BIN%\llama-server.exe" ^
  -m "%MODEL_DIR%\qwen3-4b-instruct-2507-q4_k_m.gguf" ^
  --port 8080 ^
  -c 4096

REM ---- Embedding model (port 8081) ----
REM Download bge-base-en-v1.5-q8_0.gguf from:
REM   https://huggingface.co/CompendiumLabs/bge-base-en-v1.5-gguf
REM and drop it into %MODEL_DIR%
start "embed-server" "%LLAMA_BIN%\llama-server.exe" ^
  -m "%MODEL_DIR%\bge-base-en-v1.5-q8_0.gguf" ^
  --port 8081 ^
  --embeddings ^
  -c 512

echo Started chat-server (8080) and embed-server (8081) in separate windows.
echo Leave both windows open, then run the Python backend.
pause
