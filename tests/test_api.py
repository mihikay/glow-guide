from conftest import FakeLLM, FakeNLI
from fastapi.testclient import TestClient

from glowguide.agent.graph import Advisor
from glowguide.api import app, get_advisor


def client(engine):
    adv = Advisor(engine, FakeLLM(["Barrier Repair Cream by Calm Lab costs $24.00 [P1]."] * 5), FakeNLI())
    app.dependency_overrides[get_advisor] = lambda: adv
    return TestClient(app)


def test_chat_contract(engine):
    r = client(engine).post("/chat", json={"question": "moisturizer under $30 for dry skin"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "answered" and body["citations"][0]["id"] == "P1" and body["trace"] is None


def test_chat_validates_input(engine):
    assert client(engine).post("/chat", json={"question": ""}).status_code == 422


def test_search_and_lookup_endpoints(engine):
    c = client(engine)
    r = c.post("/search", json={"query": "sunscreen with zinc oxide", "collection": "products", "k": 3}).json()
    assert r["results"][0]["id"] == "P4"
    assert c.get("/products/P1").json()["id"] == "P1"
    assert c.get("/products/NOPE").status_code == 404
    assert c.get("/ingredients/phenoxyethanol").json()["id"] == "I36522"


def test_health(engine):
    h = client(engine).get("/health").json()
    assert h["products"] == 5 and h["status"] == "ok"
