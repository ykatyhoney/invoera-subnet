"""How a test gets an answer a scorer takes: the way production does, bytes through invoera.answers.parse_answer_file.
An answer object is written with invoera.answers.answer_bytes first. There is no other way in, for tests either."""
from invoera.answers import answer_bytes, parse_answer_file


def parsed(answer, record):
    """parse_answer_file of the answer's bytes for this record: answer is bytes, an answer object or None (no
    reply)."""
    if answer is None or isinstance(answer, (bytes, bytearray)):
        return parse_answer_file(answer, record)
    return parse_answer_file(answer_bytes(answer), record)
