"""The one reader of a miner's answer file (cwm-answer), its limits, and the room an answer may take.

parse_answer_file(data, record) is the only way from an answer file's bytes to values a scorer takes: the validator,
the local check (python -m invoera.scorecheck), python -m invoera.schema and an audit get the same verdict from the
same bytes. It returns a ParsedAnswer, and every scorer (invoera.scores.score_case and score_parts,
invoera.detscore.score_parts and CaseScorer.parts, invoera.scorecheck) takes only that object, through
entries_for(parsed, record); a dict, from the json module or anywhere else, is refused (TypeError). It refuses more
than answer_cap(record) bytes, parses them with parse_answer(data, answer_value_limit(record)), reads the result
in the scenarios' shapes (invoera.schema) and holds it to the one layout our writers produce (below). A file it
refuses gives a void object, never an exception: whatever bytes a miner sends, the result is a void, partly malformed
or whole answer, and the case scores accordingly.

A ParsedAnswer carries the case id and case_hash of the record it was parsed for (never the file's own "case"
field: a file naming another case is void), the sha-256 of the bytes it was given (None when there was no reply),
the reason the case is void (or None, and only as invoera.safetext.safe_text gives it), and the entries, frozen into
tuples and read-only mappings, so what was scored is what those bytes say. These are kept by this module beside the
object, which holds nothing itself: what a scorer gets is what parse_answer_file read, whatever is done to the object,
and an object made any other way is refused. It cannot be pickled or copied: send the bytes and parse them where they
are scored. answer_bytes(answer) writes an answer object as bytes (how the public
panel's answers are written and scored, so a stored panel file is scored exactly as it was).

parse_answer(data, max_values) turns the bytes of an answer file into Python objects, or raises AnswerParseError (an
AnswerError: the case is void). It is this module's own parser, not the json module's: what a file means does not
depend on the Python version, an -X option, sys.setrecursionlimit or sys.set_int_max_str_digits.

The grammar is JSON's, narrowed to the bytes answer_bytes writes:
- the bytes are ASCII, with no whitespace anywhere (the compact layout);
- the top level is one object, with nothing after it but at most one line feed (a file may end its line);
- a string holds only the characters A-Z a-z 0-9 _ . / : - (no escape, no quote, no bracket), so the ids, the case
  and the format an answer needs fit, and nothing else does;
- a number is -?(0|[1-9][0-9]*)(.[0-9]+)?([eE][+-]?[0-9]+)?; without a fraction or exponent it is an int, else a
  float, which must be finite and either 0 written as 0 (every digit 0) or at least 2.2250738585072014e-308 in size
  (a literal that would round to infinity, to 0 or to a subnormal is refused, not changed); and every number is
  written as Python's shortest repr of its value writes it (1.5, never 1.50 or 15e-1; 0, never -0);
- true, false and null are values; NaN, Infinity and every other word are not;
- there are objects at two places only: the top level, and directly inside the top object's "answers" array (the
  entries); an object anywhere else is refused;
- no key appears twice in an object; the top object's keys are among TOP_KEYS and an entry's among ENTRY_KEYS, each
  checked when it is read.

The layout (parse_answer_file, after the scenario reader): each entry is for a query of the case, and holds only the
keys its scenario uses (invoera.schema.answer_shapes); each value has exactly its shape and holds only numbers; a
count (paths, units, loss) is a whole number of at most schema.COUNT_CHARS characters, any other number at most
schema.FLOAT_CHARS. A file outside it is void. So the longest file accepted for a case is schema.case_answer_bytes,
and answer_cap is that: no file is refused for its size that would otherwise be read. Within the layout, a number out
of its scenario's range (a negative count, a prob above 1) marks only its query malformed, and a query left out is
missing.

LIMITS bounds the file before anything is built from it: bytes, nesting depth (objects and arrays), characters of one
number, characters of one string; keys of one object are bounded by the closed key sets, which hold no more than
answer_max_keys. max_values bounds the work: the file is refused at the first
value (number, string, word, object or array) beyond it, so a file of short values costs no more to read than an
honest answer to the case; answer_value_limit(record) is that count for a case. The parser keeps its own stack, never
recursing, so depth is bounded by the limit and RecursionError cannot happen. A number is checked against its limit
before int() or float() sees it, so Python's limit on integer digits (640 at its lowest setting) is never reached.
"""
from __future__ import annotations

import errno
import hashlib
import math
import os
import re
import stat
import sys
import weakref
from types import MappingProxyType

from invoera.safetext import safe_text
from invoera.schema import (ANSWER_BYTES_MAX, COUNT_CHARS, COUNT_KEYS, FLOAT_CHARS, AnswerError, Record, _read_answer,
                            answer_shapes, case_answer_bytes, case_hash, case_values)

# The answer file's limits: these names are the contract fields they become.
LIMITS = {
    "answer_max_bytes": ANSWER_BYTES_MAX,   # the largest answer file read, in bytes, whatever the case: 2 MiB, the
                                            # most a case check_case accepts can need (schema.ANSWER_BYTES_MAX)
    "answer_max_depth": 6,                  # objects and arrays nested: answer > answers > entry > n > rows > values
    "answer_max_number_chars": 32,          # one number literal, as the grammar reads it; the layout check then holds
                                            # each number to schema.COUNT_CHARS or FLOAT_CHARS (24: the longest float
                                            # repr, with its sign; 23 for the values at or above 0 an answer holds)
    "answer_max_string_chars": 64,          # one string (a case id is 18 characters, a format 12)
    "answer_max_keys": 8,                   # keys of one object; the closed key sets (3 and 7 keys) keep every object
                                            # within it
}
ANSWER_EXTRA_VALUES = 8       # values allowed per query beyond a complete answer's (a null for an unused key, say)
TOP_KEYS = frozenset({"format", "case", "answers"})
ENTRY_KEYS = frozenset({"id", "paths", "units", "lost", "cost", "loss", "prob"})

_STRING_CHARS = "A-Za-z0-9_./:-"   # the only characters of a string, for the reader and the writer
_TOKEN = re.compile(rb"(?:([{}\[\]:,])|\"([" + _STRING_CHARS.encode() + rb"]*)\"|"
                    rb"(-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)|(true|false|null))")
_WORDS = {b"true": True, b"false": False, b"null": None}
_ZERO_DIGITS = re.compile(rb"-?[0.]+(?:[eE].*)?")


class AnswerParseError(AnswerError):
    """The bytes are not an answer file this validator reads: the case is void."""


def _fail(message: str, at: int | None = None) -> None:
    where = "" if at is None else f" at byte {at}"
    raise AnswerParseError(f"answer: {message}{where}")


def _string(text: bytes, at: int | None) -> str:
    if len(text) > LIMITS["answer_max_string_chars"]:
        _fail(f"a string longer than {LIMITS['answer_max_string_chars']} characters", at)
    return text.decode("ascii")


def _number(text: bytes, at: int | None):
    if len(text) > LIMITS["answer_max_number_chars"]:
        _fail(f"a number longer than {LIMITS['answer_max_number_chars']} characters", at)
    if not any(c in text for c in b".eE"):
        if text == b"-0":
            _fail(_NOT_SHORTEST, at)
        return int(text)
    value = float(text)
    if value == 0:
        if not _ZERO_DIGITS.fullmatch(text):
            _fail("a number too small to hold as a float", at)
    elif not math.isfinite(value) or abs(value) < sys.float_info.min:
        _fail("a number outside the range of a normal float", at)
    if float.__repr__(value).encode() != text:
        _fail(_NOT_SHORTEST, at)
    return value


_NOT_SHORTEST = "a number not written as Python's shortest repr of its value (as answer_bytes writes it)"


def parse_answer(data: bytes, max_values: int):
    """The answer file's bytes as Python objects (dict, list, str, int, float, bool, None). AnswerParseError if they
    break the grammar or a limit, or hold more than max_values values (see the module docstring)."""
    if not isinstance(data, (bytes, bytearray)):
        _fail("not bytes")
    if type(max_values) is not int or max_values < 1:
        raise ValueError("max_values must be a positive int (answer_value_limit of the case)")
    data = bytes(data)
    if len(data) > LIMITS["answer_max_bytes"]:
        _fail(f"more than {LIMITS['answer_max_bytes']} bytes")
    max_depth = LIMITS["answer_max_depth"]
    stack: list = []      # the open containers, each [container, the key waiting for its value]
    expect = "value"      # what may come next: value, value_or_end, key, key_or_end, colon, comma_or_end, end
    root = None
    pos = 0
    values = 0

    def emit(value) -> str:
        nonlocal root
        if not stack:
            root = value
            return "end"
        container, key = stack[-1]
        if isinstance(container, dict):
            container[key] = value
        else:
            container.append(value)
        return "comma_or_end"

    while True:
        m = _TOKEN.match(data, pos)
        if m is None:
            if expect == "end" and data[pos:] in (b"", b"\n"):
                break
            _fail("the file ends inside the answer" if pos == len(data) else
                  "whitespace (an answer file has none but one final line feed)" if data[pos] in b" \t\r\n" else
                  "unexpected bytes", pos)
        punct, string, number, word = m.groups()
        at, pos = m.start(m.lastindex), m.end()
        if punct in (b"{", b"["):
            if expect not in ("value", "value_or_end"):
                _fail("a value where none is expected", at)
            if len(stack) >= max_depth:
                _fail(f"nesting deeper than {max_depth}", at)
            if (punct == b"{") != (not stack or _entry_place(stack)):
                _fail("an object is the answer or one of its entries, and nothing else", at)
            values += 1
            if values > max_values:
                _fail(f"more than {max_values} values for this case", at)
            stack.append([{} if punct == b"{" else [], None])
            expect = "key_or_end" if punct == b"{" else "value_or_end"
        elif punct in (b"}", b"]"):
            is_obj = punct == b"}"
            if expect not in ("comma_or_end", "key_or_end" if is_obj else "value_or_end") \
                    or isinstance(stack[-1][0], dict) != is_obj:
                _fail("a closing bracket out of place", at)
            expect = emit(stack.pop()[0])
        elif punct == b":":
            if expect != "colon":
                _fail("a colon out of place", at)
            expect = "value"
        elif punct == b",":
            if expect != "comma_or_end":
                _fail("a comma out of place", at)
            expect = "key" if isinstance(stack[-1][0], dict) else "value"
        elif string is not None and expect in ("key", "key_or_end"):
            text, obj = _string(string, at), stack[-1][0]
            if text in obj:
                _fail(f"the key {text} twice in one object", at)
            if text not in (TOP_KEYS if len(stack) == 1 else ENTRY_KEYS):
                _fail(f"unknown key {text}", at)
            stack[-1][1] = text
            expect = "colon"
        else:
            if expect not in ("value", "value_or_end") or not stack:
                _fail("a value where none is expected", at)
            values += 1
            if values > max_values:
                _fail(f"more than {max_values} values for this case", at)
            if string is not None:
                value = _string(string, at)
            elif number is not None:
                value = _number(number, at)
            else:
                value = _WORDS[word]
            expect = emit(value)
    return root


def _entry_place(stack: list) -> bool:
    """True when the next value goes directly into the top object's "answers" array."""
    return len(stack) == 2 and stack[0][1] == "answers" and isinstance(stack[1][0], list)


def answer_values(record) -> int:
    """How many numbers a complete answer to the case holds: schema.case_values, at most ANSWER_VALUES_MAX for any
    case check_case accepts."""
    return case_values(record)


def answer_cap(record) -> int:
    """The most bytes an answer to this case may take: schema.case_answer_bytes, the longest file this module accepts
    for the case, never more than answer_max_bytes (which check_case holds every case to). So a file is never refused
    for its size when it would otherwise be read. The validator reads no more than this from the runner and plans the
    week's disk from it."""
    return min(LIMITS["answer_max_bytes"], case_answer_bytes(record))


def answer_value_limit(record) -> int:
    """The most values (numbers, strings, true/false/null, objects and arrays) parse_answer reads for this case: those
    of a complete answer in the scenarios' shapes, counted exactly, plus ANSWER_EXTRA_VALUES per query and once more
    for the answer itself (a null for a key the scenario does not use, say). A file holding more is not an answer to
    this case, and is refused once it has cost as much to read as an honest one."""
    n_p = len(record.products)
    count = 4                                              # the answer object, its format and case, its "answers"
    for q in record.queries:
        n, scenario = q.get("n") or 0, q["scenario"]
        count += 2                                         # the entry object and its id
        if scenario == "no_stockout":
            count += 1 + n                                 # paths [n][hours]
        elif scenario == "remove":
            count += 1 + n + n * (n_p - 1) + (1 if record.has_baskets else 0)   # units [n][n_p - 1][hours], lost [n]
        elif scenario == "continue":
            count += 2 + n + n * n_p + n                   # units [n][n_p][h], cost [n][h]
        elif scenario == "state_loss":
            count += 1 + n                                 # loss [n][n_p]
    return answer_values(record) + count + ANSWER_EXTRA_VALUES * (len(record.queries) + 1)


class AnswerBindingError(Exception):
    """A ParsedAnswer handed to a scorer with a record other than the one it was parsed for. The object's case comes
    from the record given to parse_answer_file, never from the file, so no miner's bytes can cause this: it is our own
    wiring (neither an AnswerError nor a ValueError, so no per-miner handler catches it)."""


NO_REPLY = "no answer file"
VOID_TEXT_LIMIT = 200     # characters of a void reason (the parser's messages are under 100)
_NO_COPY = ("a ParsedAnswer is not pickled or copied: send the answer file's bytes and call parse_answer_file "
            "where the answer is scored")
_NOT_MADE = "a scorer takes only what invoera.answers.parse_answer_file returns: pass the answer file's bytes through it"


def _tuples(x):
    """x with every list in it a tuple, nested as deep as it is (an explicit stack, no recursion)."""
    if type(x) is not list:
        return x
    stack = [(x, 0, [])]                                   # (list, next index, its items converted so far)
    while True:
        src, i, done = stack.pop()
        while i < len(src) and type(src[i]) is not list:
            done.append(src[i])
            i += 1
        if i < len(src):
            stack.append((src, i + 1, done))
            stack.append((src[i], 0, []))
            continue
        if not stack:
            return tuple(done)
        stack[-1][2].append(tuple(done))


def _freeze(entry):
    """An entry as read in its scenario's shape (a number, nested lists, or a dict of nested lists or None), with
    every list a tuple and the dict a read-only mapping."""
    if type(entry) is dict:
        return MappingProxyType({k: _tuples(v) for k, v in entry.items()})
    return _tuples(entry)


class _Facts(tuple):
    """What parse_answer_file read, kept by this module beside the object it returned (a tuple: nothing in it can be
    reassigned)."""
    __slots__ = ()

    def __new__(cls, case, case_sha256, sha256, void, entries, record):
        return tuple.__new__(cls, (case, case_sha256, sha256, void, entries, record))


# The facts of every object parse_answer_file made, keyed by that object and held weakly (an entry goes with its
# object). This, not anything the object holds, is what makes it a ParsedAnswer: the object has no fields at all, so
# nothing can be set on it, and an object made any other way (object.__new__, a copy, a look-alike) is not here.
_FACTS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _facts(parsed) -> _Facts:
    facts = _FACTS.get(parsed) if type(parsed) is ParsedAnswer else None
    if facts is None:
        raise TypeError(f"{_NOT_MADE} (got {type(parsed).__name__})")
    return facts


class ParsedAnswer:
    """An answer file as read for one case: made only by parse_answer_file, read by scorers only through entries_for.

    case, case_sha256: the case id and case_hash of the record it was parsed for. sha256: of the bytes given, None
    for no reply (no_reply). void: None, or why the file voids the case (safe_text, at most VOID_TEXT_LIMIT
    characters). These are read-only properties: the object itself holds nothing (only its identity), and what they
    return, like what entries_for returns, is what parse_answer_file stored for it in this module. It cannot be
    called, changed, subclassed, pickled or copied.
    """
    __slots__ = ("__weakref__",)

    def __init__(self, *args, **kwargs):     # calling the class, or __init__ on any object, makes nothing
        raise TypeError("a ParsedAnswer is made only by invoera.answers.parse_answer_file")

    def __init_subclass__(cls, **kwargs):
        raise TypeError("ParsedAnswer cannot be subclassed")

    def __setattr__(self, name, value):
        raise AttributeError("a ParsedAnswer cannot be changed")

    def __delattr__(self, name):
        raise AttributeError("a ParsedAnswer cannot be changed")

    def __reduce__(self):                    # pickle reaches it through object.__reduce_ex__, at every protocol
        raise TypeError(_NO_COPY)

    def __copy__(self):
        raise TypeError(_NO_COPY)

    def __deepcopy__(self, memo):
        raise TypeError(_NO_COPY)

    case = property(lambda self: _facts(self)[0], doc="The case id of the record it was parsed for.")
    case_sha256 = property(lambda self: _facts(self)[1], doc="case_hash of the record it was parsed for.")
    sha256 = property(lambda self: _facts(self)[2], doc="The sha-256 of the bytes given (None: no reply).")
    void = property(lambda self: _facts(self)[3], doc="None, or why the file voids the case.")

    @property
    def no_reply(self) -> bool:
        """True when there were no bytes at all (the runner gave no answer file): void, with sha256 None."""
        return self.sha256 is None

    def __repr__(self) -> str:
        facts = _FACTS.get(self)
        if facts is None:
            return "ParsedAnswer(not made by parse_answer_file)"
        return f"ParsedAnswer(case={facts[0]!r}, sha256={facts[2]!r}, void={facts[3]!r})"


def _new_parsed(record: Record, sha256, void, entries) -> ParsedAnswer:
    parsed = object.__new__(ParsedAnswer)
    facts = _Facts(record.case["case"], case_hash(record.case), sha256, void, entries, record)
    _FACTS[parsed] = facts
    return parsed


def parse_answer_file(data: bytes | None, record: Record) -> ParsedAnswer:
    """An answer file's bytes read for this case, as a ParsedAnswer; data None is no reply. Never raises for the bytes:
    a file refused beyond answer_cap(record) bytes (before anything is parsed), by parse_answer with
    answer_value_limit(record), or by the scenarios' shapes (invoera.schema; a file naming another case, say) gives a
    void object with the reason. Only AnswerError becomes a void; anything else is our own fault and propagates (a
    record that is not check_case's, data that is neither bytes nor None: TypeError)."""
    if type(record) is not Record:
        raise TypeError("record must be the invoera.schema.Record of the case (check_case's)")
    void_entries = MappingProxyType({q["id"]: None for q in record.queries})
    if data is None:
        return _new_parsed(record, None, NO_REPLY, void_entries)
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("an answer file is bytes (or None for no reply)")
    data = bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    cap = answer_cap(record)
    try:
        if len(data) > cap:
            _fail(f"more than {cap} bytes for this case")
        parsed = parse_answer(data, answer_value_limit(record))
        given = _read_answer(parsed, record)
        _check_layout(parsed, record)
    except AnswerError as e:
        return _new_parsed(record, sha, safe_text(str(e), VOID_TEXT_LIMIT), void_entries)
    return _new_parsed(record, sha, None, MappingProxyType({q: _freeze(a) for q, a in given.items()}))


def _check_layout(answer: dict, record: Record) -> None:
    """Hold a parsed answer (one _read_answer took) to the one layout our writers produce: each entry is for a query of
    the case and holds only its scenario's keys (schema.answer_shapes), each value has exactly its shape and holds
    numbers only, a count (schema.COUNT_KEYS) is a whole number of at most COUNT_CHARS characters and any other number
    at most FLOAT_CHARS. AnswerParseError (the case is void) otherwise. With the grammar (no whitespace, each number in
    its shortest repr), a file that passes is at most schema.case_answer_bytes long. A value out of its range still
    only marks its query malformed (the scenario reader's rule)."""
    shapes = answer_shapes(record)
    for entry in answer["answers"]:
        qid = entry["id"]
        shape = shapes.get(qid)
        if shape is None:
            _fail(f"an entry for {safe_text(qid, 40)}, which is not a query of this case")
        for key, value in entry.items():
            if key == "id":
                continue
            if key not in shape:
                _fail(f"the key {key} in the entry for {safe_text(qid, 40)}, which its scenario does not use")
            if not _laid_out(value, shape[key], key in COUNT_KEYS):
                _fail(f"{key} of {safe_text(qid, 40)} is not of its shape, or holds something other than numbers of "
                      f"the length allowed ({COUNT_CHARS} characters for a whole count, {FLOAT_CHARS} for any other)")


def _laid_out(value, dims: tuple, count: bool) -> bool:
    """value is a nested list of exactly these dimensions of numbers (int or float, never bool); a count is whole and
    written in at most COUNT_CHARS characters, any other number in at most FLOAT_CHARS."""
    level = [value]
    for d in dims:
        below: list = []
        for x in level:
            if type(x) is not list or len(x) != d:
                return False
            below.extend(x)
        level = below
    width = COUNT_CHARS if count else FLOAT_CHARS
    for x in level:
        if type(x) is int:
            if len(int.__repr__(x)) > width:
                return False
        elif type(x) is float:
            if (count and not x.is_integer()) or len(float.__repr__(x)) > width:
                return False
        else:
            return False
    return True


def entries_for(parsed: ParsedAnswer, record: Record):
    """{query id: its answer in its scenario's shape (tuples and read-only mappings), or None when missing or
    malformed}, every id None for a void answer: the one way a scorer reads a ParsedAnswer. What it returns is what
    parse_answer_file stored for this very object, never anything read from the object. TypeError for anything
    parse_answer_file did not make (a dict from the json module, an object made by object.__new__, say);
    AnswerBindingError when record is not the case it was parsed for (our own wiring)."""
    facts = _facts(parsed)
    if record is not facts[5] and (type(record) is not Record or case_hash(record.case) != facts[1]):
        raise AnswerBindingError(f"an answer parsed for case {facts[0]} given with another case's record")
    return facts[4]


class _Text(str):
    """Text answer_bytes has already written (brackets, commas, keys)."""


_STRING = re.compile(f"[{_STRING_CHARS}]*")
_LEAF_TYPES = {float, int}


def _readable(check, text: str) -> str:
    """text, once the reader's own check of such a literal (_number or _string) passes: what the reader would void is
    never written (ValueError)."""
    try:
        check(text.encode("ascii"), None)
    except AnswerParseError as e:
        raise ValueError(f"{e}: the reader would void the file, so it is not written") from None
    return text


def _written_number(x) -> str:
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ValueError("an answer holds NaN or an infinity")
        return _readable(_number, float.__repr__(x))
    return _readable(_number, int.__repr__(x))


def _scalar(x) -> str:
    if x is True or x is False or x is None:
        return {True: "true", False: "false", None: "null"}[x]
    if isinstance(x, (float, int)):
        return _written_number(x)
    if isinstance(x, str):
        if not _STRING.fullmatch(x):
            raise ValueError("an answer string holds a character outside A-Z a-z 0-9 _ . / : -")
        return f'"{_readable(_string, x)}"'
    raise TypeError(f"an answer cannot hold a {type(x).__name__}")


def readable_string(x) -> bool:
    """True when x is a str answer_bytes writes and the reader reads back: the writer's own string check, which runs
    the reader's (_STRING_CHARS only, at most answer_max_string_chars). invoera.schema.check_case holds a case's
    query ids to it, so an answer can always name its queries."""
    if type(x) is not str:
        return False
    try:
        _scalar(x)
    except ValueError:
        return False
    return True


def answer_bytes(answer) -> bytes:
    """An answer object (dicts with string keys, lists or tuples, numbers, strings, true, false, null) as an answer
    file's bytes: compact JSON in ASCII, the bytes json.dumps(answer, separators=(",", ":")) gives for it. NaN or an
    infinity, a string outside the grammar's characters, and any number or string the reader would void the file
    for (each literal is put through the reader's own check: a float that is not 0 and below 2.2250738585072014e-308
    in size, a number or string longer than its limit) raise ValueError, and anything else TypeError: our own bug,
    never written. A float is written as its shortest repr, which reads back as the same float, so parse_answer_file
    gives back exactly these values wherever the grammar allows them (an explicit stack, no recursion; the json
    module is not used in this module)."""
    out: list = []
    todo = [answer]
    while todo:
        x = todo.pop()
        if type(x) is _Text:
            out.append(x)
        elif isinstance(x, dict):
            out.append("{")
            todo.append(_Text("}"))
            items = list(x.items())
            for i in range(len(items) - 1, -1, -1):
                key, value = items[i]
                if not isinstance(key, str):
                    raise TypeError("an answer object's keys are strings")
                todo.append(value)
                todo.append(_Text(("," if i else "") + _scalar(key) + ":"))
        elif isinstance(x, (list, tuple)):
            if set(map(type, x)) <= _LEAF_TYPES:           # a row of numbers: written at once
                out.append("[" + ",".join(map(_written_number, x)) + "]")
                continue
            out.append("[")
            todo.append(_Text("]"))
            for i in range(len(x) - 1, -1, -1):
                todo.append(x[i])
                if i:
                    todo.append(_Text(","))
        else:
            out.append(_scalar(x))
    return "".join(out).encode("ascii")


def read_answer_path(path, record) -> bytes:
    """The bytes of the regular file at path, at most answer_cap(record) + 1 of them (more is refused by
    parse_answer_file without being read whole). OSError if it cannot be opened or is not a regular file: a FIFO, a
    device or a folder is refused at once, nothing read from it."""
    limit = answer_cap(record) + 1
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "not a regular file", str(path))
        chunks, size = [], 0
        while size < limit:
            chunk = os.read(fd, limit - size)
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)
