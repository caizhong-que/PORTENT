"""Shared lightweight data structures for the FLASH-RT pipeline.

An `Event` is the normalized audit record e = (src, rel, dst, timestamp, attr)
described in Section 5.2. We keep it as a slotted dataclass for memory
efficiency across millions of records.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Event:
    src: str            # source entity id
    rel: str            # normalized relation / audit operation
    dst: str            # destination entity id
    timestamp: float    # seconds (float) since epoch or stream start
    attr: str           # normalized single attribute token ("" if none)
    src_type: str = "<UNK>"   # normalized source entity type
    dst_type: str = "<UNK>"   # normalized destination entity type
    host: str = "<UNK>"       # host id (for alerts/host-hour normalization)
    obj_path: str = ""        # object path (`predicateObjectPath`), semantic channel
    parent_id: str = ""       # actor's `parentSubject` UUID (lineage link)
    ppid: str = ""            # actor's parent pid (`properties.ppid`)
    return_value: str = ""    # syscall result (`properties.returnValue`); "-1" = failure
    cmdline: str = ""         # event command line (`properties.cmdLine`)
    order: int = 0            # deterministic audit-stream tie-break order


# A node-window instance is keyed by (window_index, host, entity_id).
# Labels are attached ONLY at final evaluation via a separate mapping.
NodeWindowKey = tuple  # (int window_idx, str host, str entity_id)
