"""Prompt building functions - assemble YAML template sections with graph state."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence

from app.core.academic_calendar import (
    INTAKE_FIELD,
    cohort_label,
    describe_current_term,
    describe_student_term,
    parse_intake_year,
)
from app.core.timezone import now_ict
from app.graph.address import address_for
from app.schemas.chat_history import HistoryMessage
from app.schemas.retrieval import RetrievedChunk
from app.schemas.security import AcademicSecurityContext
from app.schemas.web_search import WebSearchResult

from .loader import get_known_metadata_fields, get_templates

_NO_DECLARED_ATTRIBUTES = "Chưa có thuộc tính nào được sinh viên xác nhận."
_NO_DEPARTMENT_ACCESS = "    - (không có phòng ban nào được cấp quyền)"
_NO_RETRIEVED_CONTEXT = "  (không có tài liệu liên quan)"
_NO_HISTORY = "  (đây là lượt đầu tiên, chưa có lịch sử)"
_HISTORY_ROLE_LABELS = {"USER": "Người dùng", "ASSISTANT": "Trợ lý"}
NOTHING = "Không có"

RECENT_HISTORY_LIMIT = 4
_RECENT_ASSISTANT_MAX_CHARS = 300
_CITATION_MARKER_PATTERN = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
_JSON_BLOCK_PATTERN = re.compile(r"```json.*?```", re.DOTALL)
# Amounts like "60.000.000" - the previous turn's figures belong to a
# different question, and would otherwise be copied into this turn's output.
_AMOUNT_PATTERN = re.compile(r"\d{1,3}(?:[.,]\d{3})+")
# The tags that frame retrieved text in `prepared_context.yaml` /
# `web_search_context.yaml` / `web_candidate_sources.yaml`. Text from a document
# or a web page that contains one of them could close the frame early and have
# what follows read as prompt rather than data.
_CONTEXT_FRAME_TAG_PATTERN = re.compile(
    r"<\s*(/?)\s*(academic_context|websearch|web_sources|current_date|current_time)\s*>",
    re.IGNORECASE,
)


def build_metadata_section(
    security: AcademicSecurityContext,
    confirmed_metadata: dict[str, str],
) -> str:
    """Build `{academic_metadata}` - two separate XML tags, JWT-verified identity
    (`academic_user_context`) vs self-declared attributes (`declared_attributes`).
    Never merged: authorization must only ever be based on the former. The form of
    address is worked out here from the role, not left to the model: told only the
    role-to-address rule, a model reading a student-like profile under SUPER_ADMIN
    went back to "mình/bạn" (16-10-2026)."""

    address = address_for(security)

    department_access_lines = (
        "\n".join(
            f"    - {entry.department_id} (access_level={entry.access_level})"
            for entry in security.department_access
        )
        or _NO_DEPARTMENT_ACCESS
    )
    return get_templates().academic_metadata.format(
        user_id=security.user_id or "(khách vãng lai)",
        role=security.role,
        address_me=address.me,
        address_you=address.you,
        department_access_lines=department_access_lines,
        declared_attributes=build_declared_attributes_section(confirmed_metadata),
    )


def build_declared_attributes_section(confirmed_metadata: Mapping[str, str]) -> str:
    """`<declared_attributes>`: what the student declared about themselves. The
    same block in the answering prompts (inside `{academic_metadata}`) and in the message
    to the classifier, so both read the profile under one tag and in one format."""

    declared_lines = (
        "\n".join(
            f"- {field}: {_declared_value(field, value)}"
            for field, value in confirmed_metadata.items()
        )
        or _NO_DECLARED_ATTRIBUTES
    )
    return get_templates().declared_attributes.format(declared_lines=declared_lines).strip()


def _declared_value(field: str, value: str) -> str:
    """The intake year carries its cohort ("2022 (khóa K18)"), so the model never
    names the cohort after the year ("K2022")."""

    if field != INTAKE_FIELD:
        return value
    year = parse_intake_year(value, now_ict().date())
    return f"{value} (khóa {cohort_label(year)})" if year is not None else value


def build_known_metadata_fields_section(*, every_scope: bool = False) -> str:
    """Render `known_metadata_fields.json` as the markdown table
    `ask_user_form_guide.yaml` embeds via `{known_metadata_fields}` - see
    that file for the field-name-reuse rule this backs. Static data (doesn't
    vary per conversation), but kept as a JSON file rather than hardcoded in
    the YAML prose so it stays easy to extend/audit as its own artifact.
    Node 10 only asks profile fields; the LLM calculation (`every_scope`) also
    names a calculation's numbers."""

    rows = "\n".join(
        f"    | {entry['concept']} | `{entry['field']}` | {entry['description']} |"
        for entry in get_known_metadata_fields()
        if entry.get("scope", "profile") == "profile"
        or (every_scope and entry.get("scope") == "calculation")
    )
    return (
        "| Khái niệm (mọi cách diễn đạt tương đương) | Tên field bắt buộc dùng lại | Ghi chú |\n"
        "    |---|---|---|\n" + rows
    )


def build_ask_user_form_guide() -> str:
    """`ask_user_form_guide.yaml`'s raw template still has one placeholder
    of its own (`{known_metadata_fields}`) that a plain `str.format()` on
    whatever embeds it (`task_2.yaml`, `json_repair.yaml`) would NOT fill in
    automatically - `.format()` doesn't recurse into an already-substituted
    value. Resolve it here once, so every caller gets the fully-rendered
    guide text.

    Uses `.replace(...)`, NOT `.format(...)`: this file's own content is full
    of literal ```json {"type": ...} example blocks, and `.format()` would
    try to parse every one of those braces as a placeholder too, raising
    `KeyError` on the first one it hits."""

    return get_templates().ask_user_form_guide.replace(
        "{known_metadata_fields}", build_known_metadata_fields_section()
    )


def build_history_section(history: Sequence[HistoryMessage]) -> str:
    """Build `{history_message}` - up to the last 15 raw messages (capped by
    the caller, see `app/api/v1/chat.py`), rendered as plain role: content
    lines. Independent of `confirmed_metadata`: this is the model's only
    view of the raw conversational flow (what was actually said, in order),
    since no other prompt section carries prior turns' text at all."""

    history_lines = (
        "\n".join(
            f"  - {_HISTORY_ROLE_LABELS.get(message.role, message.role)}: {message.content}"
            for message in history
        )
        or _NO_HISTORY
    )
    return get_templates().history_message.format(history_lines=history_lines)


def _recent_history_line(message: HistoryMessage) -> str:
    content = message.content
    if message.role == "ASSISTANT":
        # Only the topic matters here - citation markers, ask_user_form JSON
        # and amounts are noise, and a long answer is truncated to its opening.
        content = _JSON_BLOCK_PATTERN.sub("", content)
        content = _CITATION_MARKER_PATTERN.sub("", content)
        content = _AMOUNT_PATTERN.sub("...", content)
        content = content[:_RECENT_ASSISTANT_MAX_CHARS]
    content = " ".join(content.split())
    return f"- {_HISTORY_ROLE_LABELS.get(message.role, message.role)}: {content}"


def append_recent_history(query: str, history: Sequence[HistoryMessage]) -> str:
    """User prompt for the small agents: the message first, then the last
    `RECENT_HISTORY_LIMIT` history messages. The message comes first so the
    prompt is just the message itself when there is no history (first turn)."""

    recent = list(history)[-RECENT_HISTORY_LIMIT:]
    if not recent:
        return query
    history_lines = "\n".join(_recent_history_line(message) for message in recent)
    prompt = (
        f"{query}\n\n"
        "Lịch sử hội thoại gần đây (chỉ dùng để hiểu tin nhắn nối tiếp ở trên):\n"
        f"{history_lines}"
    )
    previous = last_retrieval_questions(history)
    if not previous:
        return prompt
    previous_lines = "\n".join(f"- {question}" for question in previous)
    prompt = f"{prompt}\n\n{PREVIOUS_RETRIEVAL_QUESTIONS_LABEL}\n{previous_lines}"
    slots = last_retrieval_slots(history)
    if not slots:
        return prompt
    return f"{prompt}\n{PREVIOUS_RETRIEVAL_SLOTS_LABEL} {describe_slots(slots)}"


# Named in the HyDE / classifier / decomposer prompts - change them together.
PREVIOUS_RETRIEVAL_QUESTIONS_LABEL = "Câu hỏi đầy đủ của lượt tra cứu gần nhất:"


def last_retrieval_questions(history: Sequence[HistoryMessage]) -> list[str]:
    """The standalone questions of the latest turn that retrieved, across the whole
    history and not just the recent window: each one already folds in the turns
    before it, so a chain of short follow-ups ("k19 thì sao" -> "k21" -> "hệ chính
    quy á bạn") keeps its topic after the first question has left the window (the
    "Tiếng Anh 2" of a 4-turn chain was lost, 23-11-2026). A calculation turn after
    it ends the chain - a follow-up then belongs to the calculation."""

    for message in reversed(history):
        if message.role != "ASSISTANT":
            continue
        if message.retrieval_questions:
            return list(message.retrieval_questions)
        if message.calculation:
            return []
    return []


PREVIOUS_RETRIEVAL_SLOTS_LABEL = "Ngữ cảnh của lượt đó:"
_SLOT_LABELS = {
    "chu_de": "điều đang hỏi",
    "doi_tuong": "đối tượng đang bàn",
    "hoc_phan": "học phần",
    "nganh_hoc": "ngành",
    "khoa_nhap_hoc": "khóa",
    "he_dao_tao": "hệ",
    "bac_dao_tao": "bậc",
    "co_so_hoc": "cơ sở",
}


def describe_slots(slots: Mapping[str, str]) -> str:
    """`retrieval_slots` as one line: "học phần: Cơ lưu chất; ngành: ...; khóa: K21 (nhập
    học 2025)"."""

    return "; ".join(
        f"{_SLOT_LABELS[field]}: "
        + (
            f"{cohort_label(int(value))} (nhập học {value})"
            if field == "khoa_nhap_hoc" and value.isdigit()
            else value
        )
        for field, value in slots.items()
        if field in _SLOT_LABELS
    )


def last_retrieval_slots(history: Sequence[HistoryMessage]) -> dict[str, str]:
    """The `retrieval_slots` of the turn `last_retrieval_questions` reads ({} when it has
    none, or a calculation ended the chain)."""

    for message in reversed(history):
        if message.role != "ASSISTANT":
            continue
        if message.retrieval_questions:
            return dict(message.retrieval_slots)
        if message.calculation:
            return {}
    return {}


def _neutralize_frame_tags(text: str) -> str:
    """Escape any context-frame tag inside retrieved text (`<websearch>` ->
    `&lt;websearch&gt;`) so the only real frame tags are the template's own."""

    return _CONTEXT_FRAME_TAG_PATTERN.sub(r"&lt;\1\2&gt;", text)


def _page_suffix(chunk: RetrievedChunk) -> str:
    """`", tr. X"` / `", tr. X-Y"` when the chunk carries a real page number
    (PDF only - `page_start` stays `None` for HTML/DOCX/TXT/XLSX), else `""`.
    `content` already carries its heading prefix, so this is the only
    structural metadata the builder adds."""

    if chunk.page_start is None:
        return ""
    if chunk.page_end is not None and chunk.page_end != chunk.page_start:
        return f", tr. {chunk.page_start}-{chunk.page_end}"
    return f", tr. {chunk.page_start}"


# Markdown tables at least this wide are rewritten one record per row
# (`_tables_as_records`): on a 7-column list of theses the answer model took the
# supervisor of the row below (03/11/2026, d0010, q0114, q0146, q0167).
_RECORD_TABLE_MIN_COLUMNS = 4
_TABLE_ROW_PATTERN = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEPARATOR_PATTERN = re.compile(r"^\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*$")
_GROUP_LINE_PATTERN = re.compile(r"^\s*\[[^\]]*\]\s*$")
# Header names the PDF table extractor makes up for unnamed columns carry no meaning.
_PLACEHOLDER_HEADER_PATTERN = re.compile(r"^(?:col_?\d+)?$", re.IGNORECASE)
_BR_PATTERN = re.compile(r"<br\s*/?>", re.IGNORECASE)
# Header cells that are values, not column names: a data row or a "label: value" list
# read as the header (`| 1.1 NV lễ tân | : 02 | 1.5_Trưởng phòng_ | :05 |`, `| 30 | 2103448 |`).
_VALUE_LIKE_HEADER_PATTERN = re.compile(
    r"^\s*:|:\s*$|^\d+(?:[.,]\d+)+\s|^[\d\W_]+$|_\S.*_|^.{100,}$"
)


def _table_cells(line: str) -> list[str]:
    cells = line.strip()[1:-1].split("|")
    return [" ".join(_BR_PATTERN.sub(" ", cell).split()) for cell in cells]


def _usable_header(cells: Sequence[str]) -> bool:
    """A header worth repeating on every row: wide enough, and its cells are real
    column names - distinct, few placeholders. A merged title row read as the header
    (`Ngành: ... | Ngành: ... | col_4`) would only mislabel every value."""

    names = [cell for cell in cells if not _PLACEHOLDER_HEADER_PATTERN.match(cell)]
    return (
        len(cells) >= _RECORD_TABLE_MIN_COLUMNS
        and len(set(names)) == len(names)
        and len(names) >= 0.6 * len(cells)
        and not any(_VALUE_LIKE_HEADER_PATTERN.search(name) for name in names)
    )


def _row_record(header: Sequence[str], cells: Sequence[str]) -> str | None:
    parts = []
    for position, value in enumerate(cells):
        if not value:
            continue
        name = header[position] if position < len(header) else ""
        parts.append(value if _PLACEHOLDER_HEADER_PATTERN.match(name) else f"{name}: {value}")
    return "- " + " | ".join(parts) if parts else None


def _tables_as_records(text: str) -> str:
    """Rewrite each wide Markdown table as one line per row, every cell paired with
    its column name (`- STT: 47 | Tên đề tài: ... | Giảng viên hướng dẫn: ...`), so the
    answer model reads a value on the row it belongs to instead of counting `|` across
    a long line. Narrow tables (fee tables, 2-3 columns) and all other text are kept;
    group lines (`[Học kỳ 1 > Học phần bắt buộc]`) between rows stay where they are."""

    lines = text.split("\n")
    out: list[str] = []
    header: list[str] | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        following = lines[index + 1] if index + 1 < len(lines) else ""
        if _TABLE_ROW_PATTERN.match(line) and _TABLE_SEPARATOR_PATTERN.match(following):
            cells = _table_cells(line)
            if _usable_header(cells):
                header = cells
                index += 2
                continue
            header = None
            out.extend((line, following))
            index += 2
            continue
        if header is not None and _TABLE_ROW_PATTERN.match(line):
            record = _row_record(header, _table_cells(line))
            if record:
                out.append(record)
        elif header is not None and (_GROUP_LINE_PATTERN.match(line) or not line.strip()):
            out.append(line)
        else:
            header = None
            out.append(line)
        index += 1
    return "\n".join(out)


def _document_key(chunk: RetrievedChunk) -> tuple[str, int | None]:
    """(document, position in it) from `chunk_id` = `<document_id>:<n>`; a chunk id of
    another shape stands for its own document."""

    document, _, position = chunk.chunk_id.rpartition(":")
    if document and position.isdigit():
        return document, int(position)
    return chunk.chunk_id, None


def _sibling_notes(chunks: Sequence[RetrievedChunk]) -> dict[int, str]:
    """For chunks of a document that has several chunks in the context: the order those
    chunks come in the document (`"; cùng văn bản, theo thứ tự trong văn bản: [2] → [1]"`).
    Retrieval ranks a long table's parts out of order; told nothing, the model counted
    the rows of one part only (03/11/2026, d0009, d0044)."""

    by_document: dict[str, list[tuple[int, int]]] = {}
    for number, chunk in enumerate(chunks, 1):
        document, position = _document_key(chunk)
        if position is not None:
            by_document.setdefault(document, []).append((position, number))
    notes: dict[int, str] = {}
    for parts in by_document.values():
        if len(parts) < 2:
            continue
        order = " → ".join(f"[{number}]" for _, number in sorted(parts))
        for _, number in parts:
            notes[number] = f"; cùng văn bản, theo thứ tự trong văn bản: {order}"
    return notes


def build_prepared_context_section(
    chunks: Sequence[RetrievedChunk],
    web_results: Sequence[WebSearchResult] = (),
    confirmed_metadata: Mapping[str, str] | None = None,
    question: str | None = None,
) -> str:
    """Build `{prepared_context}` - the `<academic_context>` block, chunks numbered
    to match the `[1][2]` citation indices the generation prompt asks the model to use,
    plus the `<current_time>` block (`build_current_time_section`).

    Each chunk's source is suffixed with its page number(s) when available
    (`_page_suffix`); `citation_rules.yaml` tells the LLM to cite them.

    `web_results` (WebSearchNode, only for sub-queries that found no chunk)
    fill the `<websearch>` block right below, numbered on from the last chunk
    so one `[n]` sequence covers both - `build_citations` resolves it the
    same way."""

    siblings = _sibling_notes(chunks)
    context_chunks = (
        "\n".join(
            f"  [{index}] ({_neutralize_frame_tags(chunk.source)}{_page_suffix(chunk)}"
            f"{siblings.get(index, '')}) "
            f"{_neutralize_frame_tags(_tables_as_records(chunk.content))}"
            for index, chunk in enumerate(chunks, 1)
        )
        or _NO_RETRIEVED_CONTEXT
    )
    return get_templates().prepared_context.format(
        context_chunks=context_chunks,
        web_search_context=_build_web_search_context(web_results, first_index=len(chunks) + 1),
        current_time=build_current_time_section(confirmed_metadata, question),
    )


# Relative time words, matched without diacritics: "kỳ này", "học kỳ tới", "năm nay"...
_RELATIVE_TIME = re.compile(
    r"\b(?:(?:hoc )?ky (?:nay|toi|sau|truoc)|hk (?:nay|toi|sau)|nam hoc (?:nay|toi|sau)"
    r"|nam (?:nay|sau|toi|ngoai)|hien nay|hien gio|bay gio|luc nay|dot (?:nay|toi)"
    r"|sap toi|gan nhat|moi nhat|thang (?:nay|toi|sau))\b"
)

_TERM_CAVEAT_RULE = (
    "- Học kỳ hiện tại tính theo LỊCH DỰ KIẾN chung của Trường; mỗi khoa có thể có thời gian "
    "khác. Câu trả lời nào DỰA VÀO học kỳ hiện tại phải kèm MỘT câu lưu ý để sinh viên tự xác "
    'nhận (VD "Theo lịch dự kiến của Trường, hiện là Học kỳ I năm học 2026-2027; lịch của khoa '
    'bạn có thể khác, bạn kiểm tra lại giúp mình nhé.").'
)
_NO_TERM_CAVEAT_RULE = (
    "- Câu hỏi KHÔNG nhắc tới thời gian tương đối (kỳ này, năm nay, học kỳ tới...): KHÔNG thêm "
    "câu lưu ý về học kỳ hiện tại hay lịch dự kiến của Trường."
)


def mentions_relative_time(text: str) -> bool:
    """The question uses a time word whose meaning depends on today ("kỳ này", "năm nay")."""

    decomposed = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    plain = "".join(char for char in decomposed if not unicodedata.combining(char)).lower()
    return bool(_RELATIVE_TIME.search(plain))


def build_current_time_section(
    confirmed_metadata: Mapping[str, str] | None = None, question: str | None = None
) -> str:
    """`<current_time>`: today (ICT), the current term of the provisional school
    calendar and the student's own term number (from `khoa_nhap_hoc`) - one block,
    given to every chat flow.

    The "Theo lịch dự kiến của Trường, hiện là Học kỳ I..." caveat rule is kept only when
    the question (if given) names a relative time: told it unconditionally, the model
    opened answers about thesis weights with it (25/11/2026)."""

    today = now_ict().date()
    intake = parse_intake_year((confirmed_metadata or {}).get(INTAKE_FIELD), today)
    caveat = question is None or mentions_relative_time(question)
    return get_templates().current_time.format(
        current_date=today.strftime("%d/%m/%Y"),
        current_term=describe_current_term(today),
        student_term=describe_student_term(today, intake),
        term_caveat_rule=_TERM_CAVEAT_RULE if caveat else _NO_TERM_CAVEAT_RULE,
    )


def append_current_time(prompt: str, confirmed_metadata: Mapping[str, str] | None = None) -> str:
    """For agents whose system prompt is static: the block goes into the message."""

    return f"{prompt}\n\n{build_current_time_section(confirmed_metadata)}"


def _build_web_search_context(web_results: Sequence[WebSearchResult], *, first_index: int) -> str:
    """The `<websearch>` block, or nothing at all - a turn without web
    results doesn't pay for the web-source rules in its prompt."""

    if not web_results:
        return ""
    entries = "\n".join(
        f"  [{index}] ({_page_label(result)}) {_neutralize_frame_tags(result.content)}"
        for index, result in enumerate(web_results, first_index)
    )
    return "\n" + get_templates().web_search_context.format(web_results=entries) + "\n"


def build_web_sources_section(sources: Sequence[WebSearchResult]) -> str:
    """The `<web_sources>` block of the ticket fallback, or nothing: official pages on the
    asked topic the web judge kept although their snippet lacks the answer."""

    if not sources:
        return ""
    entries = "\n".join(
        f"  - {_page_label(source)}: {_neutralize_frame_tags(source.content)}" for source in sources
    )
    return get_templates().web_candidate_sources.format(web_sources=entries)


def _page_label(result: WebSearchResult) -> str:
    year = f"; năm học {result.academic_year}" if result.academic_year else ""
    return f"{_neutralize_frame_tags(result.title)} — {_neutralize_frame_tags(result.url)}{year}"


def build_json_repair_prompt(
    previous_response: str,
    chunks: Sequence[RetrievedChunk],
    *,
    security: AcademicSecurityContext,
    confirmed_metadata: dict[str, str],
    web_results: Sequence[WebSearchResult] = (),
) -> str:
    """Build the standalone prompt for GenerationSynthesisNode's JSON-repair
    follow-up call (see `_repair_missing_ask_form` there) - no header needed,
    but `chunks` (the same `<academic_context>` the main prompt saw) IS
    needed: without it, `ask_user_form_guide`'s "copy the branch label
    verbatim from the text" rule has no text to copy from, and the repaired
    field falls back to `options: null` (free-text) even when the source
    document actually lists a finite set of options. `security`/
    `confirmed_metadata` are ALSO needed - without `<declared_attributes>`
    this call has no way to know a field was already answered in an earlier
    turn, and can re-ask it (observed live: repair re-emitted a form for
    `he_dao_tao` already present in `confirmed_metadata`). Reuses
    `build_prepared_context_section`/`build_metadata_section` so these blocks
    are built identically to the main prompt's."""

    templates = get_templates()
    return templates.json_repair.format(
        previous_response=previous_response,
        academic_context=build_prepared_context_section(chunks, web_results, confirmed_metadata),
        academic_metadata=build_metadata_section(security, confirmed_metadata),
        ask_user_form_guide=build_ask_user_form_guide(),
    )


def render_resolved_user_query(user_query: str, resolved_query: str | None) -> str:
    """Fills `{user_query}` in `chat_academic_advisory.yaml`/`json_repair.yaml`.

    When `resolved_query` (QueryTransformationNode's self-contained rewrite
    of this turn, see `extract_standalone_question`) differs from the raw
    `user_query`, both are shown: the rewrite first, since it is what the
    model should treat as the actual question (carrying forward whatever
    khóa/hệ/khối a follow-up like "còn ĐHCQ ngành CN thì sao" left implicit),
    then the verbatim text the student typed, so nothing said this turn is
    lost either. Identical strings (first turn, or a question that was
    already self-contained) render as plain `user_query` - no placeholder
    change needed in the YAML for either case."""

    resolved = (resolved_query or "").strip()
    if not resolved or resolved == user_query.strip():
        return user_query
    return f'{resolved}\n\n(Nguyên văn người dùng vừa nhắn ở lượt này: "{user_query}")'


def build_task_2_section() -> str:
    """Build `{task_2}` - `task_2.yaml` embeds `ask_user_form_guide.yaml`. Answers to a
    clarification panel arrive structured and are already folded into
    `confirmed_metadata`, so the model never re-reads a pending form."""

    return get_templates().task_2.format(ask_user_form_guide=build_ask_user_form_guide())


ARITHMETIC_NOTICE = (
    "HỆ THỐNG: câu hỏi này cần một phép tính trên số liệu của tài liệu mà không có công thức cài"
    " sẵn. BẮT BUỘC: trong câu chữ chỉ chép các số thành phần kèm [n] và nói kết quả tính ở bên"
    " dưới; đưa phép tính vào khối calc_request ở cuối; KHÔNG tự viết con số kết quả."
)
# A plain RAG turn whose question asks for a quantity derived from cited figures (a total,
# a difference, what is left; 04/11/2026, q0050/q0054/q0071): the answer must state that
# quantity - through a calc_request when no document writes it - not only list the parts.
DERIVED_QUANTITY_NOTICE = (
    "HỆ THỐNG: câu hỏi hỏi một đại lượng tổng hợp (tổng, hiệu, phần còn lại, chênh lệch)."
    " Nếu tài liệu ghi sẵn đúng con số đó thì chép kèm [n]; nếu không, nêu từng số thành phần"
    ' kèm [n], viết đại lượng đó "tính ở bên dưới" và thêm khối calc_request - KHÔNG bỏ qua'
    " đại lượng được hỏi, KHÔNG chỉ liệt kê thành phần, KHÔNG tự viết kết quả. Số tín chỉ"
    " viết dạng 4(2, 4, 8) là 4 tín chỉ (số trước ngoặc); các số trong ngoặc không cộng vào"
    " số tín chỉ và không tự diễn giải chúng."
)
# Tools of the calc_request block named only when the turn may need them.
CALC_TOOLS_NOTICE = (
    " Làm tròn theo bước (quy tắc do tài liệu hoặc chính câu hỏi nêu, VD lẻ dưới 0,25 → 0;"
    " 0,25 đến dưới 0,75 → 0,5; từ 0,75 → 1): mỗi số một khối với hàm round, KHÔNG tự làm"
    ' tròn rồi chép kết quả - VD {"type": "calc_request", "label": "Điểm 7,6 sau làm tròn",'
    ' "expression": "round(7.6; 0.5)", "unit": "điểm", "sources": []}. Kết luận đạt/không đạt'
    " theo một ngưỡng tài liệu nêu: thêm vào khối"
    ' `"condition": {"compare": ">=", "value": 5.0, "true": "Đạt", "false": "Không đạt"}`'
    " để hệ thống tự kết luận. Quy tắc, số liệu do chính câu hỏi nêu là căn cứ hợp lệ để tính."
)
_DERIVED = re.compile(
    r"tổng (?:cộng|số)|cộng lại|chênh lệch|còn (?:lại|thiếu|được)|nhiều hơn|ít hơn"
    r"|hơn bao nhiêu|gấp (?:mấy|bao nhiêu)|tất cả bao nhiêu|trung bình|làm tròn"
    r"|(?:có|thì) đạt",
    re.IGNORECASE,
)


def asks_derived_quantity(question: str) -> bool:
    """The question asks a total/difference/remainder/rounding/verdict over figures."""

    return _DERIVED.search(question or "") is not None


def build_arithmetic_notice(strict: bool, question: str = "") -> str:
    """`{arithmetic_notice}`: the per-turn reminder when the turn is a calculation question
    the registry has no formula for (deferred to the advisory path) - the model must hand
    the arithmetic to a calc_request block instead of stating a number. A plain turn whose
    question asks a derived quantity gets the softer `DERIVED_QUANTITY_NOTICE`."""

    if strict:
        return ARITHMETIC_NOTICE + CALC_TOOLS_NOTICE
    if asks_derived_quantity(question):
        return DERIVED_QUANTITY_NOTICE + CALC_TOOLS_NOTICE
    return ""


def build_calculation_results_section(titles: Sequence[str]) -> str:
    """`{calculation_results}`: titles only - never a number - of the calculations
    already shown above the advisory answer."""

    if not titles:
        return NOTHING
    return "\n".join(f"- {title} (đã tính ở trên)" for title in titles)
