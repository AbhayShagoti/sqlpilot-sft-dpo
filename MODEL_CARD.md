# SQLPilot model card

SQLPilot adapts instruction-tuned causal language models for text-to-SQL on
SQLite. Prompts include the database schema and an English question. LoRA SFT
uses Spider training SQL, and DPO prefers queries that match reference results
when executed on the corresponding training database.

## Data and intended use

[Spider](https://yale-lily.github.io/spider) is distributed under CC BY-SA 4.0.
Training and preference mining use the training databases. Evaluation uses
development databases that were held out from both training and validation.
Base model licenses and attribution are available from
[SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) and
[Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).

The model is intended for local experimentation on SQLite data. Queries can be
wrong or expensive, and matching results on one database can happen by chance.
The API validates SQL before returning or executing it. Execution is read-only
and bounded by a timeout and row cap. Results from the frozen slice should be
read alongside the question count and difficulty breakdown in each report.

## Evidence

See the [baseline, training, and adapter reports](reports/). Adapter weights
are kept in the local model directory.
