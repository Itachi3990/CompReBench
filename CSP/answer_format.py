"""Explain-then-answer format shared by all 18 CSP tasks.

Every prompt asks the model to explain briefly FIRST and then give the answer in
the task's deterministic format, after a line "FINAL ANSWER:":

    <a brief explanation, at most N short sentences>
    FINAL ANSWER:
    LABEL_1: ...
    LABEL_2: ...

N grows with the size of the problem (bigger boards need more explanation):
    Sudoku          N = grid side (4, 6 or 9)
    N-Queens        N = board side n (4 .. 12)
    graph coloring  N = number of vertices / 4, rounded up, kept within 4 .. 12

HOW THE JUDGE FINDS THE ANSWER (answer_part)
    1. Text before the last "</think>" is dropped (thinking models).
    2. The LAST line that starts with "FINAL ANSWER" (any case, markdown such as
       **, ## or > around it allowed, colon optional) splits the reply: only the
       text after it is parsed, so labels, lists or JSON written inside the
       explanation can never be read as the answer. Text on the same line after
       the marker counts as answer text ("FINAL ANSWER: DEAD_END: True").
    3. If there is no such line, or nothing that looks like an answer label
       ("SOME_LABEL:" at the start of a line) follows it, the whole reply is
       parsed instead. Every task parser reads the LAST occurrence of each of
       its labels, so an answer written at the end is still found.
    The task parsers then work exactly as before (deterministic, lenient about
    JSON slips). Scoring never looks at the explanation.

TOKEN LIMIT (token_limit)
    A cap on the reply length, sent as max_tokens to LM Studio / llama-server,
    so a small model that rambles or loops cannot run forever. It is meant to
    be far ABOVE any legitimate reply:
        explanation   N sentences x 60 tokens  (a short sentence is ~15-25 tokens)
        answer        a worst case for the problem size (every variable written
                      with every value, digits and punctuation counted
                      separately), see *_answer_tokens
        + 50 tokens for the marker, then x 3, rounded up to 256, at least 2048.
    Examples: 4x4 Sudoku 2048, 9x9 Sudoku 11008, N-Queens n=12 5888,
    a 50-vertex graph with 6 colors 7424.
"""
import math
import re

MARKER = "FINAL ANSWER:"

EXPLAIN = ("First explain briefly how you found the answer, in at most {n} short sentences.\n"
           "Then write the line FINAL ANSWER: on its own, followed by the answer.\n")

TOKENS_PER_SENTENCE = 60
SLACK = 3
MIN_TOKENS = 2048

_MARKER_RE = re.compile(r"^[ \t>#*_\-`]*FINAL[ _]ANSWER\b[ \t*_`]*[:：]?[ \t*_`]*", re.IGNORECASE | re.MULTILINE)
_LABEL_LINE_RE = re.compile(r"^[^\w\n]{0,6}[A-Z][A-Z0-9]*(?:[_ ][A-Z0-9]+)*[^\w\n]{0,4}[:=]", re.MULTILINE)


# ---------------------------------------------------------------------------
# Prompt side
# ---------------------------------------------------------------------------

def sudoku_sentences(size: int) -> int:
    return size


def queens_sentences(n: int) -> int:
    return n


def graph_sentences(num_vertices: int) -> int:
    return max(4, min(12, math.ceil(num_vertices / 4)))


def explain(sentences: int) -> str:
    """The explain-then-answer instruction placed right after "OUTPUT FORMAT:"."""
    return EXPLAIN.format(n=sentences)


# The brevity rule is repeated as the very last lines of a prompt (small models follow the last
# thing they read). prompt_generator.py switches this OFF so that prompts.jsonl, which Claude and
# GPT read, keeps its original ending; the task scripts run directly (LM Studio) and
# kaggle_run.py have it ON.
ADD_CLOSING_REMINDER = True
CLOSING = "\nREMINDER: keep the explanation brief and concise, at most {n} short sentences, then write the FINAL ANSWER: line and the answer. Do NOT write a long explanation.\n"


def closing(sentences: int, enabled=None) -> str:
    """Text appended after the prompt's last line ("" when the reminder is off)."""
    if ADD_CLOSING_REMINDER if enabled is None else enabled:
        return CLOSING.format(n=sentences)
    return ""


# ---------------------------------------------------------------------------
# Judge side
# ---------------------------------------------------------------------------

def _after_think(text: str) -> str:
    return text.rsplit("</think>", 1)[1] if "</think>" in text else text


def split_reply(text: str):
    """(explanation, answer, marker_found) for a raw reply (see the module docstring)."""
    text = _after_think(str(text))
    markers = list(_MARKER_RE.finditer(text))
    if markers:
        m = markers[-1]
        answer = text[m.end():]
        if _LABEL_LINE_RE.search(answer):
            line_start = text.rfind("\n", 0, m.start()) + 1
            return text[:line_start].strip(), answer, True
    return "", text, False


def bare_answer(text: str):
    """The text after the last FINAL ANSWER marker, or None if there is no marker or nothing
    follows it. Used by the single-label structure judges when a model writes the answer
    without its label ("FINAL ANSWER: [1, 3, 4]" instead of "MISSING: [1, 3, 4]")."""
    markers = list(_MARKER_RE.finditer(_after_think(str(text))))
    if not markers:
        return None
    rest = _after_think(str(text))[markers[-1].end():].strip()
    return rest or None


def answer_part(text: str) -> str:
    """The part of a reply the task parsers read."""
    return split_reply(text)[1]


def explanation_part(text: str) -> str:
    """The explanation before the FINAL ANSWER line ("" if there is no marker)."""
    return split_reply(text)[0]


# ---------------------------------------------------------------------------
# Token limit
# ---------------------------------------------------------------------------

def sudoku_answer_tokens(size: int) -> int:
    return size * size * (3 * size + 10)          # every cell with every digit


def queens_answer_tokens(n: int) -> int:
    return n * n * 8                               # every square as [r, c] (also covers n row-domains)


def graph_answer_tokens(num_vertices: int, num_colors: int) -> int:
    return num_vertices * (4 * num_colors + 10)    # every vertex with every color


def token_limit(sentences: int, answer_tokens: int) -> int:
    need = sentences * TOKENS_PER_SENTENCE + answer_tokens + 50
    return max(MIN_TOKENS, math.ceil(SLACK * need / 256) * 256)


def sudoku_token_limit(size: int) -> int:
    return token_limit(sudoku_sentences(size), sudoku_answer_tokens(size))


def queens_token_limit(n: int) -> int:
    return token_limit(queens_sentences(n), queens_answer_tokens(n))


def graph_token_limit(num_vertices: int, num_colors: int) -> int:
    return token_limit(graph_sentences(num_vertices), graph_answer_tokens(num_vertices, num_colors))


# The cap for the next model call. run_inference sets it for each prompt before
# calling the model (prompts are sent one at a time); the LM Studio call reads it.
_current_limit = None


def set_token_limit(limit):
    global _current_limit
    _current_limit = limit


def current_token_limit():
    return _current_limit


def lm_studio_payload(model: str, prompt: str, temperature: float, seed: int) -> dict:
    """The chat-completions request body, with max_tokens when a limit is set."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature, "seed": seed}
    if _current_limit:
        body["max_tokens"] = _current_limit
    return body


def warn_if_cut(response_json: dict):
    """Print a warning when the reply stopped at the token limit."""
    try:
        reason = response_json["choices"][0].get("finish_reason")
    except Exception:
        return
    if reason == "length":
        print(f"  ⚠️ reply stopped at the token limit (max_tokens={_current_limit})")
