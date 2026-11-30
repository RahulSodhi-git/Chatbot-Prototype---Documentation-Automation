from rag.graph_pipeline import build_graph, ABSTAIN

class FakeModel:
    def __init__(self, relevant=True, supported=True):
        self.relevant = relevant
        self.supported = supported
    def with_structured_output(self, schema):
        class Runner:
            def invoke(_, messages):
                values = {"SearchPlan": {"query": "product"},
                          "Relevance": {"relevant": self.relevant},
                          "Draft": {"answer": "Click Add product.", "citations": [1]},
                          "Verdict": {"supported": self.supported}}
                return schema(**values[schema.__name__])
        return Runner()

def run(model, hits):
    return build_graph(model, lambda q: hits).invoke({"question": "How to add product?"})

def test_verified_answer():
    r = run(FakeModel(), [{"text": "Click Add product.", "metadata": {}}])
    assert r["verified"] and r["citations"] == [1]

def test_empty_index_bounded_retry():
    r = run(FakeModel(), [])
    assert r["attempts"] == 2 and r["answer"] == ABSTAIN

def test_unsupported_answer():
    r = run(FakeModel(supported=False), [{"text": "Other", "metadata": {}}])
    assert not r["verified"] and r["answer"] == ABSTAIN
