# llm-behavior-data-pipeline

Initial scaffold.
 
## Setup

1. Create and activate virtualenv (optional):
   
   ```bash
   cd llm-behavior-data-pipeline
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Create `.env` from the sample and fill values:

   ```bash
   cp .env.sample .env
   # Edit .env to set OPENAI_API_KEY, MODEL_NAME, etc.
   ```

## Run

```bash
python generate_data.py
```

Generated CSV will be in `output/synthetic_behavior_data.csv`.