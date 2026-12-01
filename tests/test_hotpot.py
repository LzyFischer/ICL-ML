"""Offline tests for the HotpotQA prompt builder and answer metrics."""

from icl.hotpot import (build_prompt, clean_prediction, exact_match, f1_score, paragraphs,
                        sample_demos)


def _ex(i: int) -> dict:
    titles = [f"T{i}_{j}" for j in range(10)]
    return {
        "id": str(i), "question": f"Question {i}?", "answer": f"answer {i}",
        "supporting_facts": {"title": [titles[2], titles[7], titles[2]], "sent_id": [0, 1, 1]},
        "context": {"title": titles, "sentences": [[f"S{i}_{j}a.", f" S{i}_{j}b."] for j in range(10)]},
    }


def test_paragraph_settings():
    ex = _ex(0)
    assert len(paragraphs(ex, "full")) == 10
    assert [t for t, _ in paragraphs(ex, "gold")] == ["T0_2", "T0_7"]
    assert paragraphs(ex, "closed") == []
    assert paragraphs(ex, "full")[0][1] == "S0_0a. S0_0b."


def test_prompt_layout():
    ex, demos = _ex(0), [_ex(1), _ex(2)]
    p = build_prompt(ex, demos, "gold")
    assert p.endswith("Question: Question 0?\nAnswer:")
    assert p.count("Context:") == 3 and "Answer: answer 1" in p and "Answer: answer 2" in p
    assert "answer 0" not in p  # the query's answer never leaks
    assert "[T0_0]" not in p and "[T0_2]" in p
    closed = build_prompt(ex, demos, "closed")
    assert "Context:" not in closed and "S0_" not in closed
    assert len(build_prompt(ex, demos, "full")) > len(p) > len(closed)


def test_demo_sampling():
    pool = [_ex(i) for i in range(50)]
    per = sample_demos(pool, 5, 8, seed=0)
    assert all(len(d) == 8 for d in per) and per[0] != per[1]
    assert per == sample_demos(pool, 5, 8, seed=0)
    fixed = sample_demos(pool, 5, 8, seed=0, per_query=False)
    assert all(d == fixed[0] for d in fixed)
    assert sample_demos(pool, 3, 0) == [[], [], []]


def test_metrics():
    assert exact_match("The Eiffel Tower.", "eiffel tower") == 1.0
    assert exact_match("Paris", "London") == 0.0
    assert abs(f1_score("Barack Obama", "Obama") - 2 / 3) < 1e-9
    assert f1_score("yes", "no") == 0.0 and f1_score("yes it is", "yes") == 0.0
    assert f1_score("", "x") == 0.0


def test_clean_prediction():
    assert clean_prediction(" Answer: Paris\nQuestion: next") == "Paris"
    assert clean_prediction("<think>\n\n</think>\n\nyes") == "yes"
    assert clean_prediction("") == ""


def test_runner_scores_short_answers(tmp_path):
    """The generative path of the Runner scores hotpotqa tasks with EM / F1."""
    from icl.runner import Condition, Runner, build_conditions, is_generative
    from icl.tasks import TEMPLATES, ClassificationTask

    def row(i):
        return {"question": f"Q{i}?", "context": f"[T{i}] fact {i}.", "answer": f"ans {i}", "gold": f"ans {i}"}

    task = ClassificationTask("hotpotqa_gold", TEMPLATES["hotpotqa_gold"], [row(i) for i in range(20)],
                              [row(100), row(101)])

    class Fake:
        max_len = 4096
        seen = []

        def n_tokens(self, text):
            return len(text.split())

        def generate_batch(self, prompts, max_new_tokens):
            self.seen = prompts
            assert max_new_tokens == 32
            return ["The ans 100.\nQuestion: more", "ans 999"]

    assert is_generative(task)
    fake = Fake()
    rows = Runner(fake, "fake", task, tmp_path).run([Condition("shots", 2)])
    assert rows[0]["acc"] == 0.5 and abs(rows[0]["f1"] - 0.75) < 1e-9
    assert fake.seen[0].startswith("Answer the last question") and fake.seen[0].count("Context:") == 3
    assert fake.seen[0].endswith("Context:\n[T100] fact 100.\nQuestion: Q100?\nAnswer:")
    modes = {c.mode for c in build_conditions("labels", task, [], 2, 1, 1)}
    assert modes == {"gold", "random"}
    rows = Runner(fake, "fake", task, tmp_path).run([Condition("labels", 2, "random")])
    assert rows[0]["status"] == "ok"
