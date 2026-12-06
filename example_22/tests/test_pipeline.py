"""Rewriter, reranker, grounded answer and the whole pipeline, with the scripted RagFake (no Ollama)."""
from rag import NOT_FOUND_MESSAGE, GroundedAnswerer, LLMReranker, QueryRewriter, RagPipeline
from rag.answer import ERROR_MESSAGE
from tests.fakes import RagFake

HISTORY = [{"role": "user", "content": "What does PAY-409 mean?"},
           {"role": "assistant", "content": "The payment is still pending with the bank. [S1]"}]


# ---------------- rewriter ----------------

def test_a_standalone_english_question_needs_no_llm_call():
    llm = RagFake()
    rewrite = QueryRewriter(llm).rewrite("How long is a gift card valid?")
    assert rewrite.query == "How long is a gift card valid?" and llm.calls["rewrite"] == 0


def test_a_follow_up_becomes_standalone():
    rewrite = QueryRewriter(RagFake()).rewrite("and how long does that take?", HISTORY)
    assert rewrite.changed and "PAY-409" in rewrite.query


def test_hinglish_is_rewritten_even_without_history():
    rewrite = QueryRewriter(RagFake()).rewrite("paisa kat gaya par order nahi bana")
    assert rewrite.query == "Money was debited from my account but no order was created"


def test_a_rewrite_that_loses_a_code_is_not_used():
    rewrite = QueryRewriter(RagFake(drop_codes=True)).rewrite("Is AC-150 installation free?", HISTORY)
    assert rewrite.query == "Is AC-150 installation free?" and rewrite.reason == "dropped AC-150"


def test_a_failed_rewrite_falls_back_to_the_question():
    rewrite = QueryRewriter(RagFake(fail={"rewrite"})).rewrite("and that?", HISTORY)
    assert rewrite.query == "and that?" and rewrite.reason == "llm_error"


# ---------------- reranker ----------------

def test_reranker_uses_one_call_and_reorders(retriever):
    llm = RagFake()
    question = "What happens to my EMI if I return the product?"
    candidates = retriever.search(question, 8)
    result = LLMReranker(llm).rerank(question, candidates, 3)
    assert llm.calls["rerank"] == 1 and result.used_llm
    assert result.hits[0].chunk.section == "EMI and returns"


def test_reranker_drops_unrelated_passages(retriever):
    result = LLMReranker(RagFake()).rerank("Can I pay with Bitcoin?", retriever.search("Can I pay with Bitcoin?", 8))
    assert result.used_llm and result.hits == []                      # -> "not found" is now possible


def test_reranker_failure_keeps_the_fused_order_and_says_so(retriever):
    candidates = retriever.search("PAY-409", 8)
    result = LLMReranker(RagFake(fail={"rerank"})).rerank("PAY-409", candidates, 3)
    assert not result.used_llm and result.problem == "llm_error" and result.hits == candidates[:3]


def test_reranker_parse_is_strict():
    reply = '<think>x</think>{"scores": [{"id": 1, "score": 250}, {"id": 9, "score": 50}, {"id": "2", "score": "40"}, {"id": 3}]}'
    assert LLMReranker.parse(reply, 3) == {1: 100.0, 2: 40.0}
    assert LLMReranker.parse("I think passage 1 is best", 3) == {}


# ---------------- grounded answer ----------------

def test_invented_source_labels_are_removed(retriever):
    hits = retriever.search("PAY-409", 2)
    answer = GroundedAnswerer.check("PAY-409 means pending [S1][S7].", hits)
    assert answer.status == "answered" and answer.invalid_labels == ["S7"] and "[S7]" not in answer.text


def test_an_answer_without_citations_is_unverified(retriever):
    assert GroundedAnswerer.check("It is pending.", retriever.search("PAY-409", 2)).status == "unverified"


def test_not_found_and_errors_have_fixed_messages(retriever):
    assert GroundedAnswerer.check("NOT_FOUND", retriever.search("PAY-409", 1)).text == NOT_FOUND_MESSAGE
    llm = RagFake(fail={"answer"})
    assert GroundedAnswerer(llm).answer("x", retriever.search("PAY-409", 1)).text == ERROR_MESSAGE
    assert GroundedAnswerer(llm).answer("x", []).status == "not_found" and llm.calls["answer"] == 1


# ---------------- the whole pipeline ----------------

def test_pipeline_answers_with_a_checked_citation(retriever):
    result = RagPipeline(retriever, RagFake()).ask("What does error PAY-409 mean?")
    assert result.answer.status == "answered" and "PAY-409 means the payment is still pending" in result.answer.text
    assert result.answer.citations[0].source == "payments_and_emi.md" and result.reranked
    assert set(result.seconds) == {"rewrite", "retrieve", "rerank", "answer"}


def test_pipeline_says_not_found_without_asking_the_answer_model(retriever):
    llm = RagFake()
    result = RagPipeline(retriever, llm).ask("Do you sell drones with 4K cameras?")
    assert result.answer.text == NOT_FOUND_MESSAGE and llm.calls["answer"] == 0


def test_pipeline_follow_up_uses_the_conversation(retriever):
    result = RagPipeline(retriever, RagFake()).ask("and how long does that take?", HISTORY)
    assert "PAY-409" in result.query and "30 minutes" in result.context[0].chunk.text


def test_pipeline_survives_every_optional_step_failing(retriever):
    llm = RagFake(fail={"rewrite", "rerank"})
    result = RagPipeline(retriever, llm).ask("paisa kat gaya par order nahi bana")
    assert result.answer.status in ("answered", "unverified")
    assert result.degraded == ["rewrite: llm_error", "rerank: llm_error"]
