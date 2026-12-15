"""DeepSeek-V4.1 host-memory guards: the blocked Engram sum, the cache trim and the admission gate."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tensorfold.cuda.memory_gate import NoRoom  # noqa: E402
from tensorfold.families.deepseek_v41.cuda import engine, model, multi  # noqa: E402


class Peer:
    """Rank 0 of two: the other rank's copy is 3x this one's."""

    def __init__(self):
        self.calls = 0

    def all_gather(self, send, recv):
        self.calls += 1
        recv.view(2, -1)[0].copy_(send)
        recv.view(2, -1)[1].copy_(send * 3)


@pytest.mark.parametrize("n,block", [(1300, 512), (1024, 512), (7, 512), (2048, 0), (2049, 700)])
def test_sum_blocks_equals_the_whole_sum(n, block):
    x = torch.randn(n, 37)
    whole = model.Comm(Peer(), 2).sum(x).to(torch.bfloat16)
    peer = Peer()
    got = model.Comm(peer, 2).sum_blocks(x, block, torch.bfloat16)
    assert got.dtype == torch.bfloat16 and torch.equal(got, whole)
    assert peer.calls == (1 if block <= 0 or n <= block else -(-n // block))


def test_sum_blocks_on_one_rank_is_the_input_cast():
    x = torch.randn(10, 4)
    assert torch.equal(model.Comm(Peer(), 1).sum_blocks(x, 4, torch.bfloat16), x.to(torch.bfloat16))


def _engine(ceiling=None):
    """The engine's side of the gate: its ceiling (None: none set) and ``mem_room`` as the engine computes it."""
    e = SimpleNamespace(mem_ceiling=ceiling, _memory_ceiling=lambda raise_only=False: None)
    e.mem_room = lambda host: engine.DsEngine.mem_room(e, host)
    return e


def _decoder(live, room, e=None, watch=None):
    return SimpleNamespace(live=lambda: live, _host_room=lambda: room, gate_log=0.0, e=e or _engine(), watch=watch)


GIB = 2**30


def test_gate_waits_only_with_live_streams_and_a_short_host(monkeypatch, capsys):
    monkeypatch.setenv("TF_DS_MEM_FLOOR_GIB", "1.5")
    monkeypatch.setattr(multi, "ADMIT_GIB", 1.0)
    multi.MultiDecoder._gate(_decoder(2, 3 * GIB), None)                     # room: goes in
    multi.MultiDecoder._gate(_decoder(0, 1 * GIB), None)                     # nothing live: waiting would not help
    multi.MultiDecoder._gate(_decoder(2, -1), None)                          # unknown: goes in
    short = _decoder(2, 2 * GIB)
    with pytest.raises(NoRoom):
        multi.MultiDecoder._gate(short, None)
    assert "admission waits" in capsys.readouterr().out
    with pytest.raises(NoRoom):                                              # (no second line within 10 s)
        multi.MultiDecoder._gate(short, None)
    assert capsys.readouterr().out == ""
    monkeypatch.setattr(multi, "ADMIT_GIB", 0.0)
    multi.MultiDecoder._gate(short, None)                                    # off


def test_trim_is_off_below_its_threshold(monkeypatch):
    freed, slack = [], []
    trimmer = SimpleNamespace(_slack=lambda: slack.append(1))
    monkeypatch.setattr(multi.torch.cuda, "empty_cache", lambda: freed.append(1))
    monkeypatch.setattr(multi.torch.cuda, "memory_reserved", lambda *a: 1000 * 2**20)
    monkeypatch.setattr(multi.torch.cuda, "memory_allocated", lambda *a: 800 * 2**20)
    monkeypatch.setattr(multi, "TRIM", 256 * 2**20)
    multi.MultiDecoder._trim(trimmer)
    assert freed == [] and slack == []
    monkeypatch.setattr(multi.torch.cuda, "memory_allocated", lambda *a: 700 * 2**20)
    multi.MultiDecoder._trim(trimmer)
    assert freed == [1] and slack == [1]                                     # the baseline is read after a release
    monkeypatch.setattr(multi, "TRIM", -1)
    multi.MultiDecoder._trim(trimmer)
    assert freed == [1] and slack == [1]


def _torch_gap(monkeypatch, gap_mib):
    monkeypatch.setattr(multi.torch.cuda, "memory_reserved", lambda *a: (1000 + gap_mib) * 2**20)
    monkeypatch.setattr(multi.torch.cuda, "memory_allocated", lambda *a: 1000 * 2**20)


def test_slack_keeps_the_smallest_gap_seen(monkeypatch):
    d = SimpleNamespace(slack0=None)
    for gap, want in ((600, 600), (300, 300), (400, 300)):
        _torch_gap(monkeypatch, gap)
        multi.MultiDecoder._slack(d)
        assert d.slack0 == want * 2**20


def test_host_room_counts_only_the_cached_bytes_a_trim_can_return(monkeypatch):
    monkeypatch.setattr(multi, "_mem_available", lambda: 2339 * 2**20)
    d = SimpleNamespace(slack0=300 * 2**20)
    _torch_gap(monkeypatch, 800)
    assert multi.MultiDecoder._host_room(d) == (2339 + 500) * 2**20          # 500 MiB can go back
    _torch_gap(monkeypatch, 300)
    assert multi.MultiDecoder._host_room(d) == 2339 * 2**20                  # the slack is not room
    _torch_gap(monkeypatch, 100)
    assert multi.MultiDecoder._host_room(d) == 2339 * 2**20                  # (never below MemAvailable)
    d.slack0 = None                                                          # no baseline (no warm-up, no trim)
    _torch_gap(monkeypatch, 800)
    assert multi.MultiDecoder._host_room(d) == 2339 * 2**20                  # counts none of the cache
    monkeypatch.setattr(multi, "_mem_available", lambda: -1)
    assert multi.MultiDecoder._host_room(d) == -1


def test_the_gate_holds_a_head_that_is_under_the_threshold_only_by_the_slack(monkeypatch):
    """Run A of the 1.1.0 gate: MemAvailable 2,339 MiB, floor 1.5 + 1.0 GiB, about 300 MiB of slack."""

    monkeypatch.setenv("TF_DS_MEM_FLOOR_GIB", "1.5")
    monkeypatch.setattr(multi, "ADMIT_GIB", 1.0)
    monkeypatch.setattr(multi, "_mem_available", lambda: 2339 * 2**20)
    _torch_gap(monkeypatch, 300)
    d = SimpleNamespace(live=lambda: 1, slack0=300 * 2**20, gate_log=0.0, e=_engine(), watch=None)
    d._host_room = lambda: multi.MultiDecoder._host_room(d)
    with pytest.raises(NoRoom):
        multi.MultiDecoder._gate(d, None)
    d.slack0 = 0                                                             # the old reading let it through
    multi.MultiDecoder._gate(d, None)
    d.slack0 = 300 * 2**20
    monkeypatch.setattr(multi, "_mem_available", lambda: 3300 * 2**20)      # a fresh start
    multi.MultiDecoder._gate(d, None)


def test_mem_room_is_the_least_of_the_host_and_the_allocator_ceiling(monkeypatch):
    monkeypatch.setenv("TF_DS_MEM_FLOOR_GIB", "1.5")
    monkeypatch.setattr(engine.torch.cuda, "memory_reserved", lambda *a: 103 * GIB)
    monkeypatch.setattr(engine.torch.cuda, "memory_allocated", lambda *a: 102 * GIB)
    assert engine.DsEngine.mem_room(SimpleNamespace(mem_ceiling=None), 4 * GIB) == int(2.5 * GIB)
    # a ceiling set at the warm-up, 0.5 GiB over what torch holds: the host's newer room lifts it (as a raise would)
    assert engine.DsEngine.mem_room(SimpleNamespace(mem_ceiling=int(102.5 * GIB)), 4 * GIB) == int(2.5 * GIB)
    # a host now shorter than at the warm-up: the ceiling set then, not the host, is what is left under it
    assert engine.DsEngine.mem_room(SimpleNamespace(mem_ceiling=int(102.5 * GIB)), 1 * GIB) == int(-0.5 * GIB)
    assert engine.DsEngine.mem_room(SimpleNamespace(mem_ceiling=int(105 * GIB)), 3 * GIB) == int(1.5 * GIB)


def test_the_gate_goes_by_the_shortest_rank(monkeypatch, capsys):
    """The lane broke on rank 1 (e675: 1.6 GiB under its ceiling) while rank 0, which the gate read, had room."""
    monkeypatch.setenv("TF_DS_MEM_FLOOR_GIB", "1.5")
    monkeypatch.setattr(multi, "ADMIT_GIB", 1.0)
    now = multi.time.monotonic()
    watch = SimpleNamespace(peer_room={1: (int(0.4 * GIB), now)})
    with pytest.raises(NoRoom):
        multi.MultiDecoder._gate(_decoder(2, 4 * GIB, watch=watch), None)
    assert "rank 1's room 0.40 GiB" in capsys.readouterr().out
    watch.peer_room[1] = (3 * GIB, now)
    multi.MultiDecoder._gate(_decoder(2, 4 * GIB, watch=watch), None)       # both have room: goes in
    watch.peer_room[1] = (int(0.4 * GIB), now - 60.0)                        # a stale report counts for nothing
    multi.MultiDecoder._gate(_decoder(2, 4 * GIB, watch=watch), None)
    with pytest.raises(NoRoom):                                              # rank 0 short of its own room
        multi.MultiDecoder._gate(_decoder(2, int(2.2 * GIB), watch=watch), None)


def test_a_follower_reports_its_room_on_the_heartbeats():
    wd = object.__new__(multi.Watchdog)
    wd.rank, wd.timeout, wd.broken, wd.peer_room = 0, 30.0, None, {}
    chunks = [b"H", b"HR12", b"3;H", b"R-5;HR7", b"7;"]

    class Sock:
        def settimeout(self, t):
            pass

        def recv(self, n):
            if not chunks:
                wd.broken = "test over"
                return b"H"
            got = chunks.pop(0)
            if got == b"3;H":
                assert 1 not in wd.peer_room                         # half a report is no report
            if got == b"R-5;HR7":
                assert wd.peer_room[1][0] == 123
            return got

    multi.Watchdog._listen(wd, Sock(), 1)
    assert wd.peer_room[1][0] == 77
