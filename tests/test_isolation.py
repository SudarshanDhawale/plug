"""
Isolation tests — write these EARLY, before Milestone 2 is fully built.
These enforce section 5.1's isolation model as a running test suite,
not a one-time manual check.

Three failure modes, three tests:
  1. Direct ID guessing across SQLite rows (user_id ownership check)
  2. Memory/RAG leakage across Chroma collections
  3. Session state leakage if any in-memory cache is added later
"""

import pytest


@pytest.mark.skip(reason="Milestone 1 — implement once auth + trips API exist")
def test_cannot_fetch_another_users_trip_by_id():
    """User A must not be able to fetch User B's trip by guessing/
    incrementing the trip ID, even with a valid auth token for A."""
    # 1. create user A, user B
    # 2. create a trip owned by B
    # 3. authenticate as A
    # 4. GET /trips/{b_trip_id}
    # 5. assert 403 or 404 — never the data
    raise NotImplementedError


@pytest.mark.skip(reason="Milestone 5 — implement once per-user Chroma collections exist")
def test_memory_retrieval_never_crosses_users():
    """Seed user B's Chroma collection with a distinct fact. As user A,
    trigger memory retrieval. Assert B's fact never appears in A's
    retrieved context."""
    # 1. seed collection_user_b with a distinctive fact
    #    e.g. "allergic to seafood, avoid seafood restaurants"
    # 2. as user A, ask something that triggers memory retrieval
    # 3. inspect retrieved context / tool_call_log
    # 4. assert B's fact string never appears anywhere in A's context
    raise NotImplementedError


@pytest.mark.skip(reason="Only needed if an in-memory session cache is added")
def test_concurrent_sessions_do_not_share_state():
    """If a session cache is ever added for latency, simulate two
    concurrent sessions and confirm messages never cross between them."""
    raise NotImplementedError
