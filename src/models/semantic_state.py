"""Semantic behavioural components (object path class, lineage, failures).

The stock export keeps only the *subject image* name (``properties.exec``), so
the object side of an event is invisible: ``/tmp/payload`` and ``/var/log/foo``
are the same token. These components restore the object-side view as behavioural
signals entering the same benign-calibrated state as ``rar_ctr`` / ``rar_rel``.

Definitions mirror ``tools/analysis/windowed_increment_test.py`` exactly, which
is what measured the increment (structure 0.917 -> +semantics 0.950), so the
offline feature table can be used to cross-check this implementation.

Two components are new relative to that table and come from the field census
(`tools/data/export_semantic_csv.py`):

  * ``failure_rate`` - the share of the node's events whose syscall returned
    ``-1`` (``return_value`` is populated on 36.5% of events and was unused);
  * ``family_repeat`` - repetition of the node's events across its parent-pid
    family (``ppid`` is populated on 99.8% of events, against 72% for the
    ``parentSubject`` UUID link).

Everything here is label-free: the only external quantity is a *benign*
path/exec frequency table, which is what makes a class rare.
"""
from __future__ import annotations

from collections import Counter, defaultdict

from ..common.types import Event
from ..data.vocab import path_class_of

LOADER = ("libmap.conf", "ld.so.preload", "ld-elf.so", "/etc/ld.so")
CRED = ("/etc/passwd", "/etc/shadow", "/etc/master.passwd", "/.ssh/",
        "/root/", "/var/db/")
STAGING = ("/tmp", "/var/tmp", "/dev/shm")
NET_ACTIONS = ("EVENT_CONNECT", "EVENT_SENDTO", "EVENT_RECVFROM",
               "EVENT_ACCEPT", "EVENT_BIND")
WRITE_ACTIONS = ("EVENT_WRITE", "EVENT_CREATE_OBJECT", "EVENT_UNLINK",
                 "EVENT_RENAME", "EVENT_TRUNCATE",
                 "EVENT_MODIFY_FILE_ATTRIBUTES")

#: Component names this module can supply, in the order they enter the state.
COMPONENT_NAMES = (
    "path_rarity_mean", "path_rarity_max", "loader_hits", "cred_hits",
    "staging_writes", "net_remote", "exec_rarity", "failure_rate",
    "family_repeat",
)

#: Implemented and cross-checked, but **not** in the default state.
#:
#: `cmdLine` is attached to EXECUTE events and nothing else (a shard census:
#: 1,933/1,933 exec events carry it, 0/373,067 others), so "0.5% of events" only
#: means exec events are 0.5% of events - not that the field is sparse. The
#: component is correct: an independent recomputation from the CSV agrees with
#: `semantic_components` on 100.00% of 2,849 node-windows.
#:
#: It just does not pay. On the 2,849 rows where it fires it scores 0.9663
#: node-window AUROC - but those rows are "nodes that executed something",
#: an easy subset with 14 positives. Added to the semantic block it moves
#: entity AUPRC 0.1673 -> 0.1523 (worse) and leaves P@100 at 0.090
#: (`cmdline_rarity_crosscheck.json`). Kept here so a future block can re-test
#: it on another stream, not enabled by default.
EXPERIMENTAL_COMPONENT_NAMES = ("cmdline_rarity", "cmdline_rarity_max")

#: Cumulative counterparts. The offline table's best configuration combined
#: the current-window block with these (0.9494 -> 0.9653 on CADETS day-12), so
#: they are a separate, optional group.
CUMULATIVE_COMPONENT_NAMES = (
    "cum_n_events", "cum_windows_seen", "cum_loader_rate", "cum_cred_rate",
    "cum_staging_rate", "cum_net_rate",
)


def _norm_cmdline(cmdline: str) -> str:
    """Whitespace-collapsed command line; the token the rarity table is keyed on."""
    return " ".join(str(cmdline or "").split())


class PathReference:
    """Benign frequency table over path classes and exec-image names.

    Built from benign events only. `total` counts events that had a usable
    path, so ``rarity(x) = 1 - freq(x)`` is comparable with the offline
    analysis (which divided by ``total_events_with_path``).
    """

    def __init__(self) -> None:
        self.classes: Counter = Counter()
        self.execs: Counter = Counter()
        self.cmdlines: Counter = Counter()
        self.total = 0
        self.total_exec = 0
        self.total_cmd = 0

    def observe(self, ev: Event) -> None:
        cls = path_class_of(ev.obj_path)
        if cls and not cls.startswith("<"):
            self.classes[cls] += 1
            self.total += 1
        if ev.attr:
            self.execs[ev.attr] += 1
            self.total_exec += 1
        if ev.cmdline:
            self.cmdlines[_norm_cmdline(ev.cmdline)] += 1
            self.total_cmd += 1

    def rarity(self, cls: str) -> float:
        if self.total == 0:
            return 0.5
        return 1.0 - self.classes.get(cls, 0) / self.total

    def exec_rarity(self, name: str) -> float:
        if self.total_exec == 0:
            return 0.5
        return 1.0 - self.execs.get(name, 0) / self.total_exec

    def cmdline_rarity(self, cmdline: str) -> float:
        """1 - benign frequency of the exact command line (whitespace-collapsed)."""
        if self.total_cmd == 0:
            return 0.5
        key = _norm_cmdline(cmdline)
        return 1.0 - self.cmdlines.get(key, 0) / self.total_cmd

    def to_dict(self) -> dict:
        return {
            "classes": dict(self.classes),
            "execs": dict(self.execs),
            "cmdlines": dict(self.cmdlines),
            "total": self.total,
            "total_exec": self.total_exec,
            "total_cmd": self.total_cmd,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PathReference":
        ref = cls()
        ref.classes = Counter(d.get("classes", {}))
        ref.execs = Counter(d.get("execs", {}))
        ref.cmdlines = Counter(d.get("cmdlines", {}))
        ref.total = int(d.get("total", 0))
        ref.total_exec = int(d.get("total_exec", 0))
        ref.total_cmd = int(d.get("total_cmd", 0))
        return ref


def build_reference(windows) -> PathReference:
    """Accumulate a benign reference over an iterable of windows."""
    ref = PathReference()
    for win in windows:
        for ev in win.cur_events:
            ref.observe(ev)
    return ref


def semantic_components(win, ref: PathReference) -> dict[str, dict[str, float]]:
    """Current-window semantic components per evaluated node.

    Both endpoints of an event receive its object-path signal (that is the
    convention the offline table used); the parent-pid and failure signals are
    attributes of the *actor*, so they go to the source only.

    A component is ``None`` when the node has no event carrying that field; the
    caller calibrates on benign values only and treats ``None`` as unavailable
    (the state's availability mask), never as zero.
    """
    per: dict[str, dict[str, float]] = {}
    # pid -> per-relation counts, for the process-family repetition signal
    fam_rels: dict[str, Counter] = defaultdict(Counter)
    node_ppids: dict[str, set] = defaultdict(set)

    def bucket(node: str) -> dict:
        d = per.get(node)
        if d is None:
            d = per[node] = defaultdict(float)
        return d

    for ev in win.cur_events:
        src, dst = ev.src, ev.dst
        # The offline table iterates the two endpoint keys as a list, so a
        # self-loop increments the same node twice. Kept for comparability.
        keys = [src, dst]

        if ev.rel in NET_ACTIONS:
            for k in keys:
                bucket(k)["net_remote"] += 1.0

        if ev.attr:
            rar = ref.exec_rarity(ev.attr)
            for k in keys:
                d = bucket(k)
                d["exec_rarity"] += rar
                d["n_exec"] += 1.0

        cls = path_class_of(ev.obj_path)
        # A placeholder is not an object path. Counting it would make every
        # pathless event maximally rare; the offline table skips these, and
        # this must cover every token `path_class_of` returns when the path is
        # missing or unusable.
        if cls and not cls.startswith("<"):
            rar = ref.rarity(cls)
            low = ev.obj_path.lower()
            for k in keys:
                d = bucket(k)
                d["path_rarity_sum"] += rar
                d["n_path"] += 1.0
                if rar > d.get("path_rarity_max", 0.0):
                    d["path_rarity_max"] = rar
                if any(x in low for x in LOADER) or low.endswith(".so"):
                    d["loader_hits"] += 1.0
                if any(x in low for x in CRED):
                    d["cred_hits"] += 1.0
                if (ev.rel in WRITE_ACTIONS
                        and any(low.startswith(s) for s in STAGING)):
                    d["staging_writes"] += 1.0

        # Actor-only properties.
        d = bucket(src)
        if ev.ppid:
            d["n_ppid"] += 1.0
            fam_rels[ev.ppid][ev.rel] += 1
            node_ppids[src].add(ev.ppid)
        if ev.return_value:
            d["n_ret"] += 1.0
            if ev.return_value.strip() in ("-1", "-1.0"):
                d["n_fail"] += 1.0
        # Command line. CDM18 attaches `cmdLine` to EXECUTE events and nothing
        # else - a census of one shard found 1,933 of 1,933 exec events
        # carrying it against 0 of 373,067 non-exec events - so its "0.5% of
        # events" fill rate just means exec events are 0.5% of all events. It
        # is the actor's action ("this process ran X"), so it is attributed to
        # the source only, like ppid and the syscall result.
        if ev.cmdline:
            rar = ref.cmdline_rarity(ev.cmdline)
            d = bucket(src)
            d["cmdline_sum"] += rar
            d["n_cmd"] += 1.0
            if rar > d.get("cmdline_rarity_max", 0.0):
                d["cmdline_rarity_max"] = rar

    out: dict[str, dict[str, float]] = {}
    for node, d in per.items():
        # Process-family repetition: over the node's parent pids, how uniform is
        # the relation mix of the family's events. A pid that issues one kind of
        # call over and over scores high, which is the "attack nodes are
        # repetitive" signal the component table measured.
        ppids = node_ppids.get(node, set())
        fam_total = sum(sum(fam_rels[p].values()) for p in ppids)
        fam_distinct = len({
            r for p in ppids for r in fam_rels[p]
        })
        out[node] = {
            "path_rarity_mean": (
                d["path_rarity_sum"] / d["n_path"] if d.get("n_path") else None
            ),
            "path_rarity_max": (
                d["path_rarity_max"] if d.get("n_path") else None
            ),
            "loader_hits": d.get("loader_hits", 0.0),
            "cred_hits": d.get("cred_hits", 0.0),
            "staging_writes": d.get("staging_writes", 0.0),
            "net_remote": d.get("net_remote", 0.0),
            "exec_rarity": (
                d["exec_rarity"] / d["n_exec"] if d.get("n_exec") else None
            ),
            "failure_rate": (
                d["n_fail"] / d["n_ret"] if d.get("n_ret") else None
            ),
            "family_repeat": (
                1.0 - fam_distinct / fam_total if fam_total else None
            ),
            "cmdline_rarity": (
                d["cmdline_sum"] / d["n_cmd"] if d.get("n_cmd") else None
            ),
            "cmdline_rarity_max": (
                d["cmdline_rarity_max"] if d.get("n_cmd") else None
            ),
        }
    return out


def semantic_counts(win) -> dict[str, dict[str, float]]:
    """Per-node raw counters for one window, for the cumulative components.

    Mirrors the counting loop of ``tools/analysis/windowed_increment_test.py``,
    including its self-loop convention: the script iterates the two endpoint
    keys as a *list*, so an event with ``src == dst`` increments that node's
    counters twice. Reproducing that here is what lets the cumulative rates be
    compared against the offline feature table.
    """
    per: dict[str, dict[str, float]] = {}

    def bucket(node: str) -> dict:
        d = per.get(node)
        if d is None:
            d = per[node] = defaultdict(float)
        return d

    for ev in win.cur_events:
        for node in (ev.src, ev.dst):
            d = bucket(node)
            d["n_events"] += 1.0
            if ev.rel in NET_ACTIONS:
                d["net_events"] += 1.0
        cls = path_class_of(ev.obj_path)
        if cls and not cls.startswith("<"):
            low = ev.obj_path.lower()
            for node in (ev.src, ev.dst):
                d = bucket(node)
                if any(x in low for x in LOADER) or low.endswith(".so"):
                    d["loader_hits"] += 1.0
                if any(x in low for x in CRED):
                    d["cred_hits"] += 1.0
                if (ev.rel in WRITE_ACTIONS
                        and any(low.startswith(s) for s in STAGING)):
                    d["staging_writes"] += 1.0
    return {k: dict(v) for k, v in per.items()}


class CumulativeSemantics:
    """Per-entity counters accumulated over strictly earlier windows.

    ``observe`` is called once per window in stream order. It returns the
    values *before* the current window (the offline ``cumsum - current``
    convention) and then folds the current window into the running totals, so
    a component is never computed from the window it is scoring.
    """

    RATE_SOURCES = {
        "cum_loader_rate": "loader_hits",
        "cum_cred_rate": "cred_hits",
        "cum_staging_rate": "staging_writes",
        "cum_net_rate": "net_events",
    }

    def __init__(self) -> None:
        self.totals: dict[str, defaultdict] = defaultdict(
            lambda: defaultdict(float))
        self.windows_seen: defaultdict = defaultdict(int)

    def observe(self, win) -> dict[str, dict[str, float | None]]:
        current = semantic_counts(win)
        out: dict[str, dict[str, float | None]] = {}
        for node, counts in current.items():
            prior = self.totals[node]
            n = prior["n_events"]
            row: dict[str, float | None] = {
                "cum_n_events": float(n),
                "cum_windows_seen": float(self.windows_seen[node]),
            }
            for name, src in self.RATE_SOURCES.items():
                row[name] = (prior[src] / n) if n else None
            out[node] = row
        for node, counts in current.items():
            totals = self.totals[node]
            for key, value in counts.items():
                totals[key] += value
            self.windows_seen[node] += 1
        return out
