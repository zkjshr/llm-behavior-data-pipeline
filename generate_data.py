import asyncio
import json
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from tqdm.asyncio import tqdm_asyncio

try:
    from openai import AsyncOpenAI
except Exception as e:  # pragma: no cover
    AsyncOpenAI = None


DATA_DIR = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent / "output"


@dataclass
class Config:
    api_key: str
    base_url: str
    model_name: str
    num_samples_per_probe: int
    max_concurrency: int
    personas: List[Dict[str, Any]]
    scenarios: List[Dict[str, Any]]


def load_config() -> Config:
    load_dotenv(override=True)

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini").strip()
    num_samples_per_probe = int(os.getenv("NUM_SAMPLES_PER_PROBE", "3"))
    max_concurrency = int(os.getenv("MAX_CONCURRENCY", "8"))

    with open(DATA_DIR / "personas.json", "r", encoding="utf-8") as f:
        personas = json.load(f)
    with open(DATA_DIR / "scenarios.json", "r", encoding="utf-8") as f:
        scenarios = json.load(f)

    return Config(
        api_key=api_key,
        base_url=base_url or "https://api.openai.com/v1",
        model_name=model_name,
        num_samples_per_probe=num_samples_per_probe,
        max_concurrency=max_concurrency,
        personas=personas,
        scenarios=scenarios,
    )


def instantiate_scenario(probe: Dict[str, Any], params: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    description_template = probe.get("description", "")
    scenario_text = description_template.format(**params)
    return scenario_text, params


def build_prompt(persona: Dict[str, Any], scenario_text: str, action_space: Dict[str, str]) -> str:
    action_list = "\n".join([f"- {k}: {v}" for k, v in action_space.items()])
    persona_desc = persona.get("description", "")
    attrs = persona.get("attributes", {})

    return (
        f"你是一名危机行为学专家，负责模拟旅客在突发疏散情境中的当下选择。\n"
        f"请仅输出一个动作ID（如 A01），不要输出任何解释或其它文本。\n\n"
        f"[旅客画像]\n{persona['persona_id']}\n{persona_desc}\n"
        f"[画像属性]\n{json.dumps(attrs, ensure_ascii=False)}\n\n"
        f"[情境]\n{scenario_text}\n\n"
        f"[动作空间]\n{action_list}\n\n"
        f"[要求]\n- 仅输出一个动作ID，如 A01。\n- 动作ID必须来自动作空间的键集合。\n"
    )


def _build_client(cfg: Config) -> AsyncOpenAI:
    if AsyncOpenAI is None:
        raise RuntimeError("OpenAI SDK not available. Please install dependencies.")
    client = AsyncOpenAI(api_key=cfg.api_key, base_url=cfg.base_url)
    return client


class TransientAPIError(Exception):
    pass


@retry(
    reraise=True,
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=1, max=20),
    retry=retry_if_exception_type(TransientAPIError),
)
async def call_llm_api(client: AsyncOpenAI, model: str, prompt: str) -> str:
    try:
        resp = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=8,
        )
    except Exception as e:
        # Treat as transient to retry
        raise TransientAPIError(str(e))

    content = (resp.choices[0].message.content or "").strip()
    # Extract action ID pattern like A01
    m = re.search(r"\bA\d{2}\b", content)
    return m.group(0) if m else content


async def main() -> None:
    cfg = load_config()
    if not cfg.api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Provide it via .env or environment.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    client = _build_client(cfg)
    semaphore = asyncio.Semaphore(cfg.max_concurrency)

    results: List[Dict[str, Any]] = []
    tasks: List[asyncio.Task] = []

    async def run_one(persona: Dict[str, Any], probe: Dict[str, Any]) -> None:
        nonlocal results
        for _ in range(cfg.num_samples_per_probe):
            scenario_params: Dict[str, Any] = {}
            # Heuristic param generation based on known placeholders
            # Presence is scenario-dependent; we generate if referenced
            if "{smoke_density}" in probe.get("description", ""):
                scenario_params["smoke_density"] = round(random.uniform(0, 1), 3)
            if "{distance_to_danger}" in probe.get("description", ""):
                scenario_params["distance_to_danger"] = int(random.randint(10, 100))
            if "{crowd_size}" in probe.get("description", ""):
                scenario_params["crowd_size"] = int(random.randint(0, 50))
            if "{distance_to_block}" in probe.get("description", ""):
                scenario_params["distance_to_block"] = int(random.randint(3, 50))

            scenario_text, state_params = instantiate_scenario(probe, scenario_params)
            prompt = build_prompt(persona, scenario_text, probe.get("action_space", {}))

            async with semaphore:
                action_id = await call_llm_api(client, cfg.model_name, prompt)

            if action_id in probe.get("action_space", {}):
                record = {
                    **persona.get("attributes", {}),
                    **state_params,
                    "persona_id": persona.get("persona_id"),
                    "probe_id": probe.get("probe_id"),
                    "chosen_action_id": action_id,
                }
                results.append(record)

    # Create tasks
    for persona in cfg.personas:
        for probe in cfg.scenarios:
            tasks.append(asyncio.create_task(run_one(persona, probe)))

    if tasks:
        await tqdm_asyncio.gather(*tasks, desc="Generating", total=len(tasks))

    # DataFrame & save
    df = pd.DataFrame(results)
    # Validate essential columns exist (if empty, still write headers)
    expected_cols = [
        "psychology_panic_tendency",
        "psychology_follow_tendency",
        "cognition_familiarity",
        "sensory_vision_acuity",
        "physical_mobility_score",
        "social_has_dependents",
        "smoke_density",
        "distance_to_danger",
        "crowd_size",
        "persona_id",
        "probe_id",
        "chosen_action_id",
    ]
    for col in expected_cols:
        if col not in df.columns:
            df[col] = pd.Series(dtype="float64" if col not in {"persona_id", "probe_id", "chosen_action_id"} else "object")

    df = df[expected_cols]
    out_path = OUTPUT_DIR / "synthetic_behavior_data.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    asyncio.run(main())


