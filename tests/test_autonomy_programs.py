from collections import Counter
from pathlib import Path

import pytest
import torch

from blackstar.autonomy import pointers, programs, programs_score
from blackstar.autonomy.calculus import propose, request, structural
from blackstar.autonomy.programs_data import _practice, motif_after_flattening
from blackstar.composition.expressions import parse
from blackstar.composition.readers import TreeReader, tree_nodes
from blackstar.geometry.records import read

PLAN = read(Path("configs/autonomy_programs.json"))
EXAMPLES = [
    {"text": t, "domain": "real"}
    for t in ("x**3*(x+2)**4+5*(x-1)**2", "(2+z)**4*z**3+(z-1)**2*5", "x", "(2**3*x+1)**2")
]


@pytest.mark.parametrize("variant", ("global", "oracle", "pointer", "attention", "iterative"))
def test_only_oracle_can_access_markers_and_gradients(variant):
    torch.manual_seed(984)
    model = programs.build(PLAN, variant)
    x = pointers.features(EXAMPLES, oracle=variant == "oracle")
    y = torch.nn.utils.rnn.pad_sequence(
        [
            torch.tensor(structural(request(**q).expression), dtype=torch.long).reshape(-1, 4)
            for q in EXAMPLES
        ],
        batch_first=True,
        padding_value=-100,
    )
    out = model(*x)
    loss = pointers.objective(out, y)
    assert torch.isfinite(loss) and out.shape == (4, 8, 8)
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    with pytest.raises(ValueError):
        model(*pointers.features(EXAMPLES, oracle=variant != "oracle"))
    choices = pointers.predict(model, EXAMPLES)
    assert choices[2] == []
    if variant == "oracle":
        assert [p[0] for p in choices[0]] == y[0, :, 0].tolist()
    assert choices == pointers.predict(model, EXAMPLES)


def test_unprivileged_path_never_calls_annotator(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("oracle access")

    for module in (pointers, programs_score):
        monkeypatch.setattr(module, "structural", forbidden)
    for arm in ("global", "pointer", "attention", "iterative"):
        outputs = programs_score.predict(PLAN, arm, programs.build(PLAN, arm), EXAMPLES, None)
        assert outputs["answers"][2]["answer"] == "1"


def test_same_encoder_and_commutation():
    torch.manual_seed(5)
    model = programs.build(PLAN, "pointer")
    torch.manual_seed(5)
    reader = TreeReader()
    x = pointers.features(EXAMPLES)
    hidden = tree_nodes(reader.input, reader.mix, reader.norm, reader.rounds, x[0], x[1])
    logits = model(*x)
    torch.testing.assert_close(
        logits[0, 0, :6], model.outputs(hidden)[0, 1, :6], rtol=0, atol=0
    )
    # Occurrences 2 and 3 exchange places and their child bindings follow the edges.
    torch.testing.assert_close(logits[0, 1, :6], logits[1, 1, :6], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(logits[0, 1, 6:], logits[1, 1, 6:].flip(0), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(logits[0, 2], logits[1, 4], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(logits[0, 3], logits[1, 2], rtol=1e-5, atol=1e-6)


def test_feedback_does_not_use_numerals_or_name():
    batch = [{"text": t, "domain": "real"} for t in ("x**2+(x+5)**2", "z**5+(z+102)**4")]
    for values in pointers.features(batch):
        assert torch.equal(values[0], values[1])


@pytest.mark.parametrize("text", ["x*((x+3)**2*5)", "(x+3)**2*(4*x)", "(x-3)**2*x**4"])
def test_motif_cannot_hide_under_reassociation(text):
    assert motif_after_flattening(parse(text))
    assert not motif_after_flattening(parse("x**4*(x+3)+5*(x-1)**2"))


def test_intervention_does_not_change_learned_prediction():
    item = {"text": "(2*x)**2", "domain": "real"}
    target = {"program": [[1, 4, 1, 0], [0, 3, 0, 1]], "answer": "8*x", "target": [["1", "8"]]}
    wrong = propose(**item, program=[[0, 4, 1, 0], [0, 3, 0, 1]])
    before = wrong["answer"]
    variants = dict(programs_score._variants("pointer", item, target, wrong))
    for key, expected in [("pointer", False), ("given_address", True), ("given_rule", False)]:
        decision, _ = programs_score.adjudicate(item, target, variants[key])
        assert decision["verified"] is expected
    assert before == "4*x" == wrong["answer"]
    for t, d, status in programs_score.PROBES:
        assert programs_score._scope(t, d) == status


def test_malformed_output_never_reaches_symbolic_verifier(monkeypatch):
    monkeypatch.setattr(programs_score, "verdict", lambda *args: pytest.fail("unsafe text"))
    for text in (None, "print('wrong')", "x**999", "x/x"):
        scores, state = programs_score.adjudicate(
            {"text": "x", "domain": "real"},
            {"answer": "1", "target": [["0", "1"]]},
            {"answer": text, "status": "decoded"},
        )
        assert state is None and not scores["verified"]


@pytest.mark.parametrize("stage", ["pilot", "confirm"])
def test_bank_orders_preserve_exposure(stage):
    plan = _practice(PLAN, stage, PLAN["stages"][stage]["seeds"][0])
    for order in plan.values():
        assert len(order) == 300 and order[-60:] == plan["mixed"][-60:]
        assert sorted(order) == sorted(plan["mixed"])
        assert set(Counter(i for b in order for i in b).values()) == {10}
        for tier in range(3):
            batches = [b for b in order if b[0] // 160 == tier]
            assert batches == [b for b in plan["mixed"] if b[0] // 160 == tier]
            assert len(batches) == 100
