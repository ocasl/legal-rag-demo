"""tests/test_rag.py —— 关键行为的单元测试：切分、引用校验、拒答、接口、LLM 降级。"""
import pytest
from fastapi.testclient import TestClient

from app import pipeline as pipeline_mod
from app.loader import cn2int, load_corpus
from app.main import app
from app.pipeline import RagPipeline
from app.validator import validate

client = TestClient(app)


@pytest.fixture(scope="module")
def rag():
    return RagPipeline()


def test_cn2int():
    assert cn2int("八十一") == 81
    assert cn2int("二百七十三") == 273
    assert cn2int("十") == 10
    assert cn2int("三十二") == 32


def test_split_by_article():
    chunks = load_corpus()
    ids = {c.id for c in chunks}
    assert len(chunks) == 27
    assert {"刑法-81", "刑法-86", "刑事诉讼法-273", "监狱法-32", "减刑假释规定-23"} <= ids
    c81 = next(c for c in chunks if c.id == "刑法-81")
    # 第81条有三款，必须完整在同一个块里
    assert "不得假释" in c81.text and "所居住社区的影响" in c81.text
    assert all(c.source.startswith("http") for c in chunks)


def test_no_unfounded_clause_in_corpus():
    """现行法中没有依据的表述绝不能进库。"""
    text = "".join(c.text for c in load_corpus())
    assert "除具有重大立功表现外，不得假释" not in text


def test_validator_rejects_fabricated_citation(rag):
    hits = rag.retriever.search("累犯可以假释吗", 5)
    fake = {"answer": "可以。", "citations": [{"law": "刑法", "article": 999, "quote": "累犯可以假释"}]}
    valid, notes = validate(fake, hits)
    assert valid == [] and any("检索结果之外" in n for n in notes)


def test_validator_rejects_rewritten_quote(rag):
    hits = rag.retriever.search("累犯可以假释吗", 5)
    top = hits[0]["chunk"]
    bad = {"answer": "x", "citations": [{"law": top.law, "article": top.article, "quote": "这句话原文里没有"}]}
    valid, notes = validate(bad, hits)
    assert valid == [] and any("找不到" in n for n in notes)


def test_out_of_scope_refused(rag):
    r = rag.ask("离婚后孩子抚养权归谁？")
    assert r.refused and r.citations == []


def test_extractive_answer_has_valid_citation(rag):
    r = rag.ask("检察院觉得法院的假释裁定不对，多少天内要提出纠正意见？")
    assert not r.refused and r.mode == "extractive"
    assert r.citations[0].law == "刑事诉讼法" and r.citations[0].article == 274
    assert "二十日以内" in r.answer


def test_llm_hallucinated_article_is_refused(rag, monkeypatch):
    """模拟 LLM 编了一个条号：引用校验应拦下并拒答。"""
    monkeypatch.setattr(pipeline_mod, "llm_configured", lambda: True)
    monkeypatch.setattr(pipeline_mod, "generate_llm", lambda q, h: {
        "answer": "依据刑法第九十九条，累犯可以假释。",
        "citations": [{"law": "刑法", "article": 99, "quote": "累犯可以假释"}],
        "confidence": 0.95})
    r = rag.ask("累犯可以假释吗？")
    assert r.refused and r.mode == "llm"


def test_llm_failure_falls_back_to_extractive(rag, monkeypatch):
    def boom(q, h):
        raise TimeoutError("upstream timeout")
    monkeypatch.setattr(pipeline_mod, "llm_configured", lambda: True)
    monkeypatch.setattr(pipeline_mod, "generate_llm", boom)
    r = rag.ask("有期徒刑的假释考验期是多长？")
    assert r.mode == "extractive" and not r.refused
    assert any("降级" in n for n in r.validation_notes)


def test_api_health_and_ask():
    assert client.get("/health").json()["status"] == "ok"
    resp = client.post("/ask", json={"question": "无期徒刑假释后考验期限是几年？"})
    body = resp.json()
    assert resp.status_code == 200
    assert set(body) >= {"answer", "citations", "confidence"}
    assert body["citations"][0]["article"] == 83


def test_api_rejects_empty_question():
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_llm_http_path_parses_openai_response(rag, monkeypatch):
    """不连真实模型：替换 httpx.post，返回一个 OpenAI 格式、外面包了 ```json 的回答。"""
    import httpx
    from app import generator

    content = ('```json\n{"answer": "有期徒刑的假释考验期限为没有执行完毕的刑期（刑法第八十三条）。",'
               ' "citations": [{"law": "刑法", "article": 83, "quote": "有期徒刑的假释考验期限，为没有执行完毕的刑期"}],'
               ' "confidence": 0.9}\n```')

    def fake_post(url, json, headers, timeout):
        assert url == "http://fake-llm/v1/chat/completions"
        assert headers["Authorization"] == "Bearer test-key"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]},
                              request=httpx.Request("POST", url))

    monkeypatch.setenv("LLM_BASE_URL", "http://fake-llm/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    monkeypatch.setattr(generator.httpx, "post", fake_post)
    r = rag.ask("有期徒刑的假释考验期是多长？")
    assert r.mode == "llm" and not r.refused
    assert r.citations[0].article == 83 and r.confidence == 0.9


def test_extractive_picks_the_exception_sentence(rag):
    """回归测试：早期版本问"累犯可以假释吗"会摘出"……可以假释"那句，答反了。"""
    r = rag.ask("累犯可以假释吗？")
    assert "不得假释" in r.answer


def test_list_article_returns_items(rag):
    """"应当遵守下列规定："后面的（一）（二）……要一起带上。"""
    r = rag.ask("被宣告假释的人要遵守哪些规定？")
    assert "（四）离开所居住的市、县或者迁居" in r.answer
