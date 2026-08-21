# Where the extraction agents' LLM calls go: Aitta (CSC), not an external vendor

**Status: decided, not yet implemented.** Blocks nothing today — the four
agents in `agents/` stay interface-only until M4 — but the choice was open and
is worth settling before M4 starts rather than during it.

## The service

**Aitta** (`https://aitta-api.csc.fi`) is CSC's inference service: open-weight
models served on LUMI hardware, behind an **OpenAI-compatible API**.

| | |
|---|---|
| Base URL | `https://aitta-api.csc.fi/openai/v1` |
| Auth | bearer token from `https://aitta-auth.csc.fi/myToken` — **tied to a LUMI project**, valid 90 days |
| Client | the stock `openai` Python package; no vendor SDK |
| Models | 22, several vision-capable — enumerated and tested below |
| Callable from | anywhere with internet, including a LUMI login node |
| Limits | per-user requests/minute; HTTP 429 means back off ~1 minute |

```python
import openai

client = openai.OpenAI(
    api_key=os.environ["AITTA_API_KEY"],
    base_url="https://aitta-api.csc.fi/openai/v1",
)
```

Verified 2026-08-21: token obtained by the project owner and present in the
untracked, gitignored `.env` as `AITTA_API_KEY`. `/openai/v1/models` returns
200 and chat completions work, text and vision alike — see below.

Reference: `https://docs.lumi-supercomputer.eu/laif/inference/aitta/` and
`https://github.com/marlon-tobaben/lumi-aif-ellis-summer-school-2026`
(`aitta.py`).

## Vision: resolved, and measured

**Status: token in hand, endpoint exercised, vision confirmed on a real
round-trip.** 2026-08-21, from `uan01`.

### The roster, enumerated from `/openai/v1/models`

22 models. Not the docs' list — this is what the service actually served on
the day, and it differs from the published summary (a dedicated
`Qwen3-VL-...` appears that the docs do not name, and `gemma-3-27b-it` sits
alongside `gemma-4-31b-it`):

```
Qwen/Qwen3-VL-30B-A3B-Thinking      <- dedicated vision-language
Qwen/Qwen3.6-27B                    <- vision-language, dense
Qwen/Qwen3.6-35B-A3B                <- vision-language, MoE
google/gemma-4-31b-it               google/gemma-3-27b-it
mistralai/Ministral-3-14B-Reasoning-2512
openai/gpt-oss-120b                 meta-llama/Llama-3.3-70B-Instruct
MiniMaxAI/MiniMax-M2.7              Qwen/Qwen3-Coder-Next
LumiOpen/Llama-Poro-2-70B-Instruct  LumiOpen/Poro-34B-chat
swiss-ai/Apertus-70B-Instruct-2509  swiss-ai/Apertus-8B-Instruct-2509
allenai/OLMo-7B-0724-Instruct       TinyLlama/TinyLlama-1.1B-Chat-v1.0
Unbabel/Tower-Plus-9B               TurkuNLP/gpt3-finnish-small
AI-Sweden/gpt-sw3-20b-instruct      NCSR-Demokritos/kaLlamaki
lightonai/modernbert-embed-large    intfloat/multilingual-e5-large  (embeddings)
```

### The test that mattered

Agent ② (`vlm_extractor`) has to read observables off figures. So rather than
trust the label "vision-capable", the probe generated a Birch-Murnaghan E(V)
curve **with parameters we chose**, rendered it as an ordinary matplotlib
figure, and asked for them back. Ground truth was ours, so the answer is
checkable rather than plausible:

| quantity | ground truth | `Qwen/Qwen3.6-27B` read |
|---|---:|---:|
| V₀ (Å³/atom) | 20.30 | **20.3** |
| E_min (eV/atom) | −5.4250 | **−5.425** |
| number of markers | 7 | **7** |

Three for three, in 26.4 s. **Agent ② is viable on Aitta**, and the
OCR/generation split stays incidental rather than becoming an architectural
constraint.

### Operational findings M4 will need

These cost an afternoon to find and are not in the docs:

1. **Models cold-start, and the first request can exceed the gateway
   timeout.** A trivial text prompt to a cold `Qwen3.6-27B` took **56.8 s**;
   `openai/gpt-oss-120b` never returned inside 200 s and the first vision
   attempt came back **HTTP 504 Gateway Time-out** from the proxy, not from
   the model. `GET /model/{id}/queue` (note: `/` in the model id becomes `~`
   in the path) reports queue length, and `GET /worker` lists which models
   have a live worker. `POST /model/{id}/preload` exists to warm one
   deliberately. A batch runner must warm a model before timing anything, and
   must treat 504 as "retry", not "failed".
2. **Thinking mode silently eats the whole token budget.** With reasoning on
   and `max_tokens=600`, the vision call returned **`content: ""`** and 600
   completion tokens — no error, no warning, an empty string that a careless
   caller would record as "the model found nothing in the figure". Passing
   `chat_template_kwargs: {"enable_thinking": false}` produced the correct
   answer in a third of the time. This is the single most dangerous behaviour
   found: an empty extraction is indistinguishable from a `missing` field, and
   §8's whole point is that `missing` must be a real measured state.
3. **The API surface is more than OpenAI-compatible.** `/openapi.json`
   documents `/model`, `/worker`, `/downtimes` and `/accounting/events`
   alongside `/openai/v1/*`. Worth using: `/downtimes` before a long M6 batch,
   `/accounting/events` to attribute cost.

## Why this rather than an external API

1. **It removes M4's hardest non-technical blocker.** `NOTES/lemat-integration.md`
   lists "API keys" as a precondition for the LeMat-Synth work and therefore
   for all four agents. A project-tied token that any LUMI account holder can
   mint themselves is a much lower bar than procuring commercial API credit,
   and it means a new person can reproduce the extraction half, not just the
   run half. PLAN.md S5.7's standard — "a new person with a LUMI account runs
   one command" — should hold for extraction too.
2. **It is on the same allocation and the same governance.** Papers we batch
   through it stay inside CSC. That matters for PLAN.md S9's open licensing
   question ("which corpus can we legally batch-process?"): sending a
   publisher's PDF to a third-party API and sending it to the machine the
   project is already allocated on are different questions, and the second is
   easier to answer.
3. **Open weights are reproducible in a way a hosted proprietary model is
   not.** PLAN.md S8 requires provenance on every number; an extraction is a
   number-producing step. `gpt-oss-120b` at a stated version can in principle
   be re-run years later. A vendor endpoint silently updated underneath us
   cannot, and M4's whole acceptance criterion is field-level precision/recall
   that has to stay comparable across time.
4. **The two-phase caching pattern still applies** (PLAN.md S2, S8): OCR and
   figure detection once, model-dependent extraction on top. Being
   OpenAI-compatible means swapping extractor models to compare them — which
   is exactly what that pattern exists to enable — costs a `model=` string.

## What this does NOT change

- **Aitta is a control-plane service.** It needs the network, so it belongs on
  the login node with the rest of extraction (S5.1). A compute-plane job must
  never call it, and `execute/offline.py` would fail the task if it tried.
- **No API key in a job script. Ever** (S5.1). `AITTA_API_KEY` lives in the
  environment or `.env` — which is now gitignored, having previously not been.
- **It does not weaken S4.7's critic rule.** The critic votes on text-vs-table
  consistency only; whether a cutoff is physically reasonable stays
  deterministic in `validate/physics.py`, regardless of how good the model is.
- **It does not unblock M4.** S7's ordering still puts M1's gold set first —
  building the thing that predicts ground truth before the ground truth exists
  is how you tune against vibes.

## Mistral

An untracked `.env` in this repo holds a `MISTRAL_API_KEY`. LeMat-Synth's
existing OCR path is Mistral OCR, so that key is directly useful for the
*document-loading* half even if generation moves to Aitta — PLAN.md S2 says to
test their OCR path before reaching for `docling` or `marker`. Treat the two as
separate choices: OCR provider and extraction-model provider need not match.

## Open questions for M4

- Are Aitta's rate limits compatible with a 400-paper batch, or does
  `BatchRunner`'s existing retry/caching need tuning for a 429-heavy path?
- Does the 90-day token expiry need handling in a long M6 run, or is a run
  always short enough not to care?
