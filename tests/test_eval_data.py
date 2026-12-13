from collections import Counter

import pytest

from evals import data
from evals.data import Message, load_slice, stratified_sample


@pytest.fixture
def fake_msgs():
    labels = ["scam"] * 60 + ["safe"] * 30 + ["spam"] * 10
    return [Message(f"t-{i}", f"text {i}", "Unknown", lab, "x", "real") for i, lab in enumerate(labels)]


def test_sample_is_stratified_deterministic_and_nested(fake_msgs):
    a = stratified_sample(fake_msgs, 20)
    b = stratified_sample(fake_msgs, 20)
    assert [m.id for m in a] == [m.id for m in b]
    assert Counter(m.label for m in a) == {"scam": 12, "safe": 6, "spam": 2}
    assert {m.id for m in stratified_sample(fake_msgs, 10)} <= {m.id for m in a}


def test_unverified_sg_rows_are_refused(tmp_path, monkeypatch):
    (tmp_path / "sg_slice.csv").write_text(
        "id,text,sender,label,scam_type,source_url,verified\n"
        "sg-1,Your DBS card is locked,DBS,scam,bank,https://x,yes\n"
        "sg-2,Claim your prize,+6591234567,scam,prize,https://y,no\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    with pytest.raises(ValueError, match="sg-2"):
        load_slice("sg")


def test_adversarial_slice_loads():
    rows = load_slice("adversarial")
    assert 15 <= len(rows) <= 25
    assert all(r.is_scam for r in rows)
