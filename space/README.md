---
title: SQLPilot
sdk: gradio
sdk_version: 5.49.1
python_version: "3.11"
app_file: app.py
suggested_hardware: zero-a10g
---

Ask questions about the public Spider concert or flight database. SQLPilot
shows the generated query and runs it against read-only SQLite.

Set the Space variable `SQLPILOT_MODEL` to the Hub repository containing the
merged SQLPilot model and tokenizer. Set the Space hardware to ZeroGPU.
See [database attribution](data/README.md).
