# LeMat-Synth integration: fork vs. depend

**Status: answered.** Cloned to
`/users/harshise/benchmarking-agent/vendor/lematerial-llm-synthesis` — one
level *above* this repo, deliberately: it is reference material to read, not a
dependency to vendor, and putting it inside the tree would invite exactly the
`uv add` that section Q2 argues against. Read on 2026-08-21. PLAN.md S7 M0 step 1–2. The three questions this note was opened
to answer now have answers, and the answer to the headline one is
**neither fork nor depend — take the two pieces that transfer and leave the
pipeline.**

Not run end to end. The porosity case study needs PDFs we do not have and a
Mistral OCR call per paper; what is recorded below comes from reading the
code, which is enough to settle the structural questions and is where the
disagreement with PLAN.md S2's default assumption comes from.

## Q1 — Can `DomainConfig` express "the unit of extraction is a *calculation*"?

**No, and the obstruction is in the type signature, not the prompts.**

`domain_metrics/base.py`:

```python
class BaseTextMetricExtractor(ABC):
    def extract(self, paper_text: str, materials: list[str]) -> dict[str, Any]:
        """Returns: Dict mapping material name -> domain metric dict."""
```

The return shape is `{material_name: {metric: value}}`, and `material_name` is
the primary key throughout — `BaseVLMMetricProcessor.process` takes
`materials: list[str]` and `plot_mappings: list[PlotMaterialMapping]` and
returns the same shape.

litbench's unit is a **(system, method, protocol, observable)** tuple. The
collision is concrete and common: a paper reporting Si diamond with **PBE and
PBE+U**, or with two different cutoffs, produces two different V₀ values for
one material name. Keyed on the material, the second silently overwrites the
first. That is not a schema inconvenience — S4.3 makes the functional a
*stratification variable* ("Split every reported number by functional family.
**Never average across them**"), so a data structure that cannot hold two
methods for one material cannot express the thing this project measures.

The deeper mismatch is conceptual. LeMat-Synth models *synthesis → material →
performance*: a procedure yields a substance, which has properties. Its
material-extraction prompts say so in as many words — "materials that were
actually **synthesized**, not just mentioned". litbench models
*system + method → observable*, where the method is **co-equal with** the
system rather than being a recipe that produced it. `DomainConfig` has no slot
for the method at all.

## Q2 — Fork or depend?

**Neither.** PLAN.md S2's default assumption was fork; overturning it.

Against **depend**: their `pyproject.toml` pins `torch>=2.5.0,<2.12.0` plus
`transformers`, `timm`, `peft`, `docling`, `playwright`, `streamlit`,
`gcsfs`, `jupyterlab`. Adding that to litbench's control-plane environment
drags a **second torch** in beside the ROCm one — the exact S5.7 failure that
killed cotainr, arriving through the front door this time. It is also ~30
heavyweight dependencies for two ideas.

Against **fork**: a fork inherits the `{material: -> metric}` spine from Q1,
which is the part that does not fit, and inherits maintenance of a pipeline
whose middle (synthesis extraction, performance linking, series-to-material
mapping) litbench has no use for.

**So: reimplement small, and copy what genuinely transfers.** Two things do:

1. **The LLM registry pattern**, `utils/llms.py`. `LLMConfig(model, api_key,
   api_base, extra_kwargs)` with a name→config map, resolved through
   litellm/dspy. It is already provider-agnostic — the registry contains an
   OpenRouter entry with a custom `api_base`, which is *structurally identical*
   to what Aitta needs:

   ```python
   "aitta-qwen3.6-27b": LLMConfig(
       model="openai/Qwen/Qwen3.6-27B",
       api_key=os.getenv("AITTA_API_KEY"),
       api_base="https://aitta-api.csc.fi/openai/v1",
       extra_kwargs={"enable_thinking": False},   # see NOTES/llm-inference.md
   )
   ```

   This is worth copying wholesale. It is also the answer to "how does agent
   ② swap models for the M4 comparison" — a registry key.

2. **The two-phase cache split**, `runners/batch_runner.py`. `phase="synthesis"`
   writes OCR + figure extraction to `cache_dir/_cache/<paper_id>/`;
   `phase="vlm"` reads that cache and runs only the model-dependent half,
   needing no PDFs at all. That is exactly PLAN.md S2/S8's "OCR once,
   model-dependent extraction on top", implemented, and it is what makes
   comparing extractor models affordable.

What to leave: `DomainConfig`, `SynthesisPerformancePipeline`,
`domain_metrics/`, the performance linker, and `services/llm_api/claude.py`
(hardcoded Anthropic with a price table that **raises `ValueError` on an
unrecognised model name** — it would reject every Aitta model by construction).

## Q3 — Does `BatchRunner`'s SI detection handle per-paper SI PDFs?

**Yes, and it is better than we would have written first.** `utils/si_utils.py`
is 60 lines: `find_si_file()` looks beside the main PDF for
`<stem>{_SI,-SI,_Supporting,_Supplementary,_supp,…}.{pdf,md,txt}`, and
`is_si_file()` keeps SI files out of the main paper list so they are never
processed as papers in their own right. `models/paper.py` carries `si_text`
as a first-class field alongside the body text, and the HF loader maps it from
a `text_si` column.

PLAN.md S9's open question — "do we need per-paper SI PDFs as separate inputs,
and does `BatchRunner`'s SI detection already handle that?" — is therefore
**answered: yes, it does.** For litbench this matters more than it does for
them: S7 M1's structure-resolution path `cif_in_si` is named after the SI, and
a protocol table lives there at least as often as in the body.

Adopt the convention (a filename-suffix pair, SI excluded from the paper list,
`si_text` as a separate field on the paper record) rather than the module.

## What this changes elsewhere

- `extract/domain_config.py` (`DFTDomainConfig`) should **not** mirror
  `DomainConfig`. Its key must be a calculation, not a material. It stays
  `NotImplementedError` until M4, but the shape question is now settled.
- The four agents in `agents/` remain interface-only until M1's gold set
  exists — S7's ordering is unchanged by any of this.
- PLAN.md S2's "fork LeMat-Synth" line needs correcting to the above.
