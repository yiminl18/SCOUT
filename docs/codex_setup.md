# Codex / Claude CLI Setup (for the agentic strategies)

The `agent_codex*` / `agentic_codex*` rule strategies shell out to the **Codex CLI**, and
`agent_claude` / `agentic` shell out to the **Claude CLI**. This is only needed for those
strategies — the `llm_coarse` + Pareto-refiner path uses the Python `openai` client
directly and does **not** need any external CLI.

---

## TL;DR — export the key before running

The Codex CLI reads `AZURE_OPENAI_API_KEY` from the environment. If your key file is in
`key: value` (YAML-style) form, extract just the `api_key:` value — exporting the whole
file yields a bogus string and Azure returns 401:

```bash
export AZURE_OPENAI_API_KEY=$(awk -F': ' '/^api_key:/{print $2; exit}' "$AZURE_KEY_FILE")
```

For the cheaper model, point `AZURE_KEY_FILE_MINI` at its key file and use that instead.

---

## Config file (`~/.codex/config.toml`)

```toml
model = "<your-chat-deployment>"
model_provider = "azure"
model_reasoning_effort = "high"

[model_providers.azure]
name = "Azure OpenAI"
base_url = "https://<your-resource>.openai.azure.com/openai/v1"
env_key = "AZURE_OPENAI_API_KEY"
wire_api = "responses"
```

Notes:
- The `base_url` uses the Azure `/openai/v1` "responses" preview endpoint (matching
  `wire_api = "responses"`). Replace `<your-resource>` with your Azure OpenAI resource name.
- The Python SDK path (`src/models/gpt54.py`) reads its own endpoint/deployment from your
  `local/azure.json` config (see the main README), which is a *different* URL shape from the
  Codex `responses` endpoint — configure each independently.
- Provider name `azure` is a built-in reserved name in the Codex CLI.

---

## Invocation

```bash
# Set the key once per shell
export AZURE_OPENAI_API_KEY=$(awk -F': ' '/^api_key:/{print $2; exit}' "$AZURE_KEY_FILE")

# Codex one-shot, non-interactive
codex --ask-for-approval never \
      exec --json --color never \
      --model <your-chat-deployment> \
      --cd /path/to/repo \
      --sandbox danger-full-access \
      "<prompt>"
```

For the cheaper model, swap the `--model` value and use the mini key file.

---

## Troubleshooting a 401

```
{"type":"error","message":"unexpected status 401 Unauthorized: Access denied due to invalid subscription key or wrong API endpoint…"}
```

Usually means the wrong field was exported. Check the key you extracted, and sanity-check
the key + endpoint with curl, bypassing the CLI entirely:

```bash
curl -sS -w "\nHTTP %{http_code}\n" \
  -X POST "https://<your-resource>.openai.azure.com/openai/v1/responses" \
  -H "api-key: $AZURE_OPENAI_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"<your-chat-deployment>","input":"ping"}'
```

`HTTP 200` with a JSON body means the key + endpoint are good; `401` means the env var is wrong.

---

## Repo wrappers that invoke an external agent CLI

All rely on `AZURE_OPENAI_API_KEY` being exported in the calling shell:

- `src/rule_gen/agent_codex.py` — agentic rule generation with Codex as the backbone.
- `src/rule_gen/agent_claude.py` — agentic rule generation with Claude as the backbone.
- `src/baseline/agentic_rule_full_data.py` (+ `_gpt54.py`, `_gpt54mini.py`) — rule-end-to-end
  baseline: one Codex session per question over the full corpus.
- `src/baseline/agentic_codex_qa.py`, `agentic_codex_qa_all.py` — per-`(question, doc)` and
  amortized whole-corpus Codex QA baselines.
