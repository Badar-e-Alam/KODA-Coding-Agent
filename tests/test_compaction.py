"""Tests for coding_agent/compaction.py (no real model, no network)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from coding_agent import compaction


class FakeGraph:
    def __init__(self, messages, event=None):
        self.values = {"messages": messages}
        if event is not None:
            self.values["_summarization_event"] = event
        self.updates: list[tuple[dict, dict, str]] = []

    async def aget_state(self, config):
        return SimpleNamespace(values=self.values)

    async def aupdate_state(self, config, update, as_node=None):
        self.updates.append((config, update, as_node))

    def get_graph(self):
        return SimpleNamespace(nodes={"model": 1})


def _engine():
    model = GenericFakeChatModel(messages=iter([AIMessage(content="SUMMARY TEXT")] * 5))
    return compaction.build_manual_compaction_engine(model, backend=None)


def _convo(n):
    out = []
    for i in range(n):
        out.append(HumanMessage(content=f"q{i}", id=f"h{i}"))
        out.append(AIMessage(content=f"a{i}", id=f"a{i}"))
    return out


def test_compact_thread_keeps_tail_and_writes_event(monkeypatch):
    monkeypatch.setenv("KODA_COMPACT_KEEP_MESSAGES", "4")
    msgs = _convo(6)  # 12 messages
    graph = FakeGraph(msgs)
    res = asyncio.run(compaction.compact_thread(graph, _engine(), {"configurable": {}}))

    assert res.compacted and res.reason == "ok"
    assert res.summarized_messages == len(msgs) - 4
    assert "SUMMARY TEXT" in res.summary
    (_, update, as_node), = graph.updates
    event = update["_summarization_event"]
    assert event["cutoff_index"] == len(msgs) - 4  # recent tail of 4 is preserved
    assert event["file_path"] is None
    assert "SUMMARY TEXT" in str(event["summary_message"].content)
    assert as_node == "model"  # fallback node when the idle node is absent
    # Raw messages are untouched (non-destructive).
    assert graph.values["messages"] == msgs


def test_compact_thread_nothing_to_compact_for_short_chat(monkeypatch):
    monkeypatch.setenv("KODA_COMPACT_KEEP_MESSAGES", "6")
    graph = FakeGraph(_convo(2))
    res = asyncio.run(compaction.compact_thread(graph, _engine(), {}))
    assert not res.compacted and graph.updates == []


def test_compact_thread_empty_state():
    graph = FakeGraph([])
    res = asyncio.run(compaction.compact_thread(graph, _engine(), {}))
    assert not res.compacted and res.reason == "Nothing to compact yet."
    assert graph.updates == []


def test_idle_node_prefers_todolist_after_model():
    g = SimpleNamespace(get_graph=lambda: SimpleNamespace(
        nodes={"TodoListMiddleware.after_model": 1}))
    assert compaction._idle_as_node(g) == "TodoListMiddleware.after_model"


# ── clear-tool-uses rule ───────────────────────────────────────────────


def _tool_convo(n):
    msgs = [HumanMessage(content="go")]
    for i in range(n):
        msgs.append(AIMessage(content="", tool_calls=[
            {"name": "read_file", "args": {"file_path": f"f{i}"}, "id": f"c{i}"}]))
        msgs.append(ToolMessage(content=f"BIG RESULT {i}", tool_call_id=f"c{i}",
                                name="read_file"))
    return msgs


def test_clear_tool_uses_replaces_old_results_keeps_latest(monkeypatch):
    monkeypatch.setenv("KODA_CONTEXT_EDIT_TRIGGER_TOKENS", "10")
    monkeypatch.setenv("KODA_CONTEXT_EDIT_KEEP", "2")
    mw = compaction.build_context_editing_middleware()
    edit = mw.edits[0]
    msgs = _tool_convo(5)
    edit.apply(msgs, count_tokens=lambda m: 10_000)

    results = [m for m in msgs if isinstance(m, ToolMessage)]
    assert [m.content for m in results[:3]] == ["[cleared]"] * 3
    assert [m.content for m in results[3:]] == ["BIG RESULT 3", "BIG RESULT 4"]
    # Tool inputs are preserved.
    calls = [m.tool_calls[0]["args"] for m in msgs if isinstance(m, AIMessage)]
    assert calls[0] == {"file_path": "f0"}


def test_clear_tool_uses_below_trigger_changes_nothing(monkeypatch):
    monkeypatch.setenv("KODA_CONTEXT_EDIT_TRIGGER_TOKENS", "100000")
    monkeypatch.setenv("KODA_CONTEXT_EDIT_KEEP", "1")
    edit = compaction.build_context_editing_middleware().edits[0]
    msgs = _tool_convo(3)
    edit.apply(msgs, count_tokens=lambda m: 5)
    assert all("BIG RESULT" in m.content for m in msgs if isinstance(m, ToolMessage))


def test_context_editing_defaults_and_disable(monkeypatch):
    monkeypatch.delenv("KODA_CONTEXT_EDIT_TRIGGER_TOKENS", raising=False)
    monkeypatch.delenv("KODA_CONTEXT_EDIT_KEEP", raising=False)
    edit = compaction.build_context_editing_middleware().edits[0]
    assert edit.trigger == 100_000 and edit.keep == 3 and edit.placeholder == "[cleared]"
    for off in ("0", "off", "FALSE"):
        monkeypatch.setenv("KODA_CONTEXT_EDIT_TRIGGER_TOKENS", off)
        assert compaction.build_context_editing_middleware() is None
    monkeypatch.setenv("KODA_CONTEXT_EDIT_TRIGGER_TOKENS", "junk")
    assert compaction.build_context_editing_middleware().edits[0].trigger == 100_000
