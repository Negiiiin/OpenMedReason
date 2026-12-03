import json

import pytest

import jsonio


def _write(tmp_path, name, content):
    p = tmp_path / name
    p.write_text(content, encoding="utf-8")
    return p


def test_basic_array(tmp_path):
    p = _write(tmp_path, "a.json", '[\n{"a": 1},\n{"b": 2}\n]\n')
    assert list(jsonio.iter_records(p)) == [{"a": 1}, {"b": 2}]


def test_empty_array(tmp_path):
    assert list(jsonio.iter_records(_write(tmp_path, "e.json", "[]"))) == []
    assert list(jsonio.iter_records(_write(tmp_path, "e2.json", "[   \n  ]"))) == []


def test_nested_and_string_brackets(tmp_path):
    # A ']' inside a string value must not be mistaken for the array end.
    p = _write(tmp_path, "n.json", '[{"x": [1, 2, 3], "y": "]"}]')
    assert list(jsonio.iter_records(p)) == [{"x": [1, 2, 3], "y": "]"}]


def test_bulk_one_chunk(tmp_path):
    # Many small records pulled in a single read must not be dropped
    # (the regression that the previous char-by-char reader had).
    recs = [{"id": i, "v": "x" * 5} for i in range(5000)]
    p = _write(tmp_path, "big.json", json.dumps(recs))
    assert list(jsonio.iter_records(p)) == recs


def test_small_chunk_size_spanning_objects(tmp_path):
    # Objects larger than the chunk must accumulate across reads.
    recs = [{"id": i, "v": "y" * 50} for i in range(200)]
    p = _write(tmp_path, "s.json", json.dumps(recs))
    with p.open(encoding="utf-8") as f:
        assert list(jsonio.iter_json_array(f, chunk_size=8)) == recs


def test_jsonl(tmp_path):
    p = _write(tmp_path, "x.jsonl", '{"a": 1}\n\n{"b": 2}\n')
    assert list(jsonio.iter_records(p)) == [{"a": 1}, {"b": 2}]


def test_missing_open_bracket(tmp_path):
    p = _write(tmp_path, "bad.json", '{"a": 1}')
    with pytest.raises(ValueError):
        list(jsonio.iter_records(p))


def test_truncated_array(tmp_path):
    p = _write(tmp_path, "trunc.json", '[{"a": 1},')
    with pytest.raises(ValueError):
        list(jsonio.iter_records(p))
