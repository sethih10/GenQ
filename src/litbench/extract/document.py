"""PDF -> text, cached. The first half of PLAN.md S2/S8's two-phase split.

> "OCR and figure detection once, model-dependent extraction on top."

That split is the reason this module exists separately from the agents. Text
extraction from a PDF is deterministic, slow-ish, and identical for every
model you might then run over it; comparing two extractor models (which is
M4's whole acceptance criterion) should cost two LLM calls, not two OCR
passes. LeMat-Synth arrived at the same design -- `BatchRunner` caches
`phase="synthesis"` output so `phase="vlm"` needs no PDFs at all
(NOTES/lemat-integration.md).

**Control plane only** (S5.1). Reads files, and the OCR fallback makes a
network call.

Two loaders, in order:

1. `pypdf` -- local, free, and correct for any PDF with a text layer, which
   is nearly every paper published since ~2000 and every arXiv submission.
2. Mistral OCR -- for scanned PDFs. Not implemented here yet; what *is*
   implemented is the detection that tells you which one you need, because a
   scanned PDF read by `pypdf` returns almost-empty text rather than failing,
   and an extractor handed almost-empty text will confidently report that the
   paper stated nothing. That is a fabricated `missing`, and S7 M6's headline
   number is a count of `missing` fields -- so this specific silent failure
   corrupts the project's primary output.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Below this many characters per page, a PDF is almost certainly scanned
# images rather than text. Chosen from the low end of real papers: a sparse
# two-column page with a full-page figure still carries a caption and a
# running header. It is a smell test, not a measurement, and it errs toward
# false alarms because the failure it guards against is silent.
_MIN_CHARS_PER_PAGE = 120


class DocumentError(RuntimeError):
    """A PDF we could not turn into trustworthy text. Never downgraded into
    empty text -- see the module docstring."""


@dataclass
class Document:
    """One paper's text, plus enough provenance to cite the extraction."""

    text: str
    n_pages: int
    source_path: str
    sha256: str
    loader: str

    @property
    def chars_per_page(self) -> float:
        return len(self.text) / self.n_pages if self.n_pages else 0.0

    def looks_scanned(self) -> bool:
        return self.chars_per_page < _MIN_CHARS_PER_PAGE


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalise(text: str) -> str:
    """Undo the two things PDF text layers do that break span matching.

    Hyphenated line breaks ("exchange-\\ncorrelation") and hard-wrapped
    sentences turn one phrase into two, so an evidence span quoted by the
    model never matches the source and the verification in
    `agents/text_extractor/agent.py` rejects a correct extraction.
    """
    text = re.sub(r"-\n(?=[a-z])", "", text)          # de-hyphenate line breaks
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    text = re.sub(r"(?<![\n.])\n(?![\n•\-\d])", " ", text)  # unwrap soft breaks
    text = re.sub(r"[ \t]{2,}", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_pdf(path: Path | str, cache_dir: Optional[Path | str] = None) -> Document:
    """Extract text from a PDF, caching the result beside it.

    The cache key is the file's sha256, not its name: two copies of the same
    paper share one extraction, and an edited PDF is never served stale text
    under a provenance record that says otherwise (S5.5).
    """
    source = Path(path)
    if not source.is_file():
        raise DocumentError(f"no such PDF: {source}")
    digest = sha256_file(source)

    cache_path = None
    if cache_dir is not None:
        cache_path = Path(cache_dir) / f"{digest}.txt"
        if cache_path.is_file():
            text = cache_path.read_text(encoding="utf-8")
            return Document(
                text=text,
                n_pages=text.count("\f") + 1,
                source_path=str(source),
                sha256=digest,
                loader="cache",
            )

    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - exercised without the extra
        raise DocumentError(
            "pypdf is required to read PDFs: uv sync --extra extract"
        ) from exc

    reader = PdfReader(str(source))
    pages = [page.extract_text() or "" for page in reader.pages]
    document = Document(
        text=normalise("\f".join(pages)),
        n_pages=len(pages),
        source_path=str(source),
        sha256=digest,
        loader="pypdf",
    )

    if document.looks_scanned():
        raise DocumentError(
            f"{source.name}: {document.chars_per_page:.0f} characters per page over "
            f"{document.n_pages} pages -- this PDF has little or no text layer, so it "
            "needs OCR (Mistral OCR, control plane) rather than pypdf. Refusing to "
            "hand near-empty text to an extractor: it would report every field as "
            "`missing`, and that fabricated `missing` is what PLAN.md S7 M6 counts."
        )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(document.text, encoding="utf-8")
    return document


# Section headings a methods section hides behind, in the order they are
# usually numbered. Used to narrow what the extractor reads: a 30-page paper
# is mostly results, and the fields agent 1 wants are in one or two sections.
_METHOD_HEADINGS = (
    r"computational\s+(details|methods?|approach)",
    r"method(s|ology)?\s+and\s+computational\s+details",
    r"(theoretical|calculation|simulation)\s+(details|methods?)",
    r"^\s*(?:[IVX]+|\d+)[\.\s]+(computational|method|theoretical|model)",
    r"^\s*method(s|ology)?\s*$",
)


def method_section(text: str, max_chars: int = 12000) -> Optional[str]:
    """Best-effort slice of the methods section.

    Returns `None` rather than a guess when no heading matches -- the caller
    then sends the whole paper, which is slower and more accurate. A wrong
    slice is worse than no slice: it makes a stated field look `missing`, and
    S7 M6's deliverable is precisely a count of `missing` fields.
    """
    for pattern in _METHOD_HEADINGS:
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if match:
            return text[match.start() : match.start() + max_chars]
    return None


def observable_window(text: str, max_chars: int = 6000) -> str:
    """Where a paper states its results: the abstract, and the opening of the
    introduction where they are almost always previewed again.

    Measured: handed only the methods section, the extractor correctly returned
    every method field and reported every observable as `missing` -- because
    SrTiO3's lattice constant and bulk modulus are in its *abstract*. Reporting
    `missing` for a value stated in the paper's second sentence is the exact
    error S7 M6's headline number cannot survive.
    """
    return text[:max_chars]


def method_window(text: str, max_chars: int = 6000) -> tuple[str, str]:
    """Where a paper states how it calculated. Falls back to the head of the
    paper when no methods heading matches -- and says so, because a caller that
    knows it got the fallback can send the whole paper instead."""
    section = method_section(text, max_chars=max_chars)
    if section is None:
        return text[:max_chars], "no methods heading found; used the front matter"
    return section, "methods section"


def extraction_window(text: str, max_chars: int = 14000) -> tuple[str, str]:
    """The slice of a paper agent 1 should read, and a label saying which.

    Method fields and observables live in different places, and sending only
    one of them costs real accuracy -- measured: handed just the methods
    section, the extractor correctly returned every method field and reported
    every observable as `missing`, because SrTiO3's lattice constant and bulk
    modulus are in its *abstract*. Reporting `missing` for a value the paper
    states in its second sentence is the exact error S7 M6's headline number
    cannot survive.

    So: the front matter (title, abstract, and the opening of the
    introduction, where results are almost always previewed) plus the methods
    section. Falls back to the head of the paper when no methods heading
    matches -- and says so, because a caller that knows it got the fallback
    can send the whole paper instead.
    """
    front = text[:4000]
    section = method_section(text, max_chars=max_chars - len(front))
    if section is None:
        return text[:max_chars], "front matter (no methods heading found)"
    return f"{front}\n\n[...]\n\n{section}", "front matter + methods section"


def extraction_window(text: str, abstract_chars: int = 4000, method_chars: int = 20000) -> str:
    """The slice of a paper agent 1 should read.

    Not the methods section alone, and not the whole paper.

    Measured on the M0.5 ordinary paper: sending only the detected methods
    section returned every observable as `missing` -- correctly, because
    SrTiO3's lattice constant and bulk modulus are in its **abstract**, and
    the methods section genuinely does not state them. A narrower window does
    not make an extractor more careful; it manufactures `missing` fields, and
    S7 M6's headline number is a count of exactly those.

    So: the front of the paper (title, abstract, and usually the introduction's
    summary of results) plus the methods section. Method fields live in the
    second, reported values in the first, and neither window alone can produce
    a complete spec.

    The whole paper would also work and is what `--whole-paper` does. It costs
    more tokens, and on a long paper it buries the two regions that matter in
    twenty pages of discussion -- which is a different way to lose a field.

    **The window sizes were measured, not chosen.** At `method_chars=9000` the
    extractor returned `functional: "GGA"`, `kpoints: missing` and
    `eos_fit_form: missing` on the M0.5 ordinary paper. All three are stated
    in that paper -- "the GGA potential given by Perdew and Wang 1992", "56
    special k points in the IBZ", "Murnaghan's equation of state" -- and all
    three fell outside the slice. The model was answering correctly about text
    it had never been shown.

    That is the most instructive failure this pipeline has produced so far,
    because it is invisible from the output: three fabricated `missing` fields
    with no error, no warning, and a plausible-looking spec. **When an
    extraction looks under-informative, suspect the window before the model.**
    """
    front = text[:abstract_chars]
    section = method_section(text, max_chars=method_chars)
    if section is None:
        return text[: abstract_chars + method_chars]
    if section.startswith(front[: min(len(front), 200)]):
        return text[: abstract_chars + method_chars]
    return f"{front}\n\n[... omitted ...]\n\n{section}"
