"""VF decisions about intermediate storage and same-address handoffs."""
from dataclasses import replace

from .model_types import UnsupportedModelError


def partition(scope, old_vf, vf, schedule):
    """Return (private entries to drop, reserve alternative fan-out)."""
    if old_vf == vf or not scope.has_vf:
        return (), False
    # Only a proved max-parallel -> ub-aware private edge can disappear.
    # all-op may bypass fusion and does not imply all intermediates disappear.
    if vf == "ub-aware-op" and old_vf == "max-parallel" and scope.hidden and not scope.unresolved_vf:
        return scope.hidden, False
    # A rebuilt layout can account for fan-out without identifying every edge.
    # With neither proof nor reservation, let VF replay resolve the request.
    if (not schedule or schedule.vf_reserve is None or old_vf != "max-parallel" or vf not in ("ub-aware-op", "all-op")):
        raise UnsupportedModelError("vf_partition_unknown")
    return (), True


def narrow_stores(entries, pairs):
    """Allow a narrow write at the last wide read, keeping the larger allocation."""
    # A later reader, overlapping rotation, or independent destination alias
    # invalidates this overwrite even if the two element counts match.
    by_id = {e.entry_id: e for e in entries}
    for a, b in pairs:
        left, right = by_id[a], by_id[b]
        chain = [e for e in entries if left.alias_group and e.alias_group == left.alias_group]
        if (left.fixed_count == right.fixed_count == 1 and not right.alias_group
                and all(e.fixed_count == 1 and e.lifetimes[0].end <= left.lifetimes[0].end for e in chain)
                and left.size_bytes == 2 * right.size_bytes and left.lifetimes[0].end == right.lifetimes[0].start):
            group = left.alias_group or a
            by_id[a] = replace(left, alias_group=group)
            by_id[b] = replace(right, size_bytes=left.size_bytes, alias_group=group, origin="vf_narrow_store")
    return tuple(by_id.values())


def consume_exchange(scope, entries):
    # A static one-shot producer/consumer handoff can become the head
    # of a local VF storage chain. Never rebind a rotating exchange,
    # a DMA destination or the middle of an existing chain.
    if scope.groups or scope.cross_groups or not scope.name.endswith("_mix_aiv"):
        return entries
    by_id = {e.entry_id: e for e in entries}
    for e in entries:
        f = scope.access[e.entry_id]
        if (not f.coupled or f.marked or f.protected or f.dma or e.alias_group or e.fixed_count != 1 or len(f.uses) != 1
                or f.vf != [(min(f.uses), "read")]):
            continue
        point = min(f.uses)
        # The single read must hand off to a unique equal-sized output in this loop.
        outputs = []
        for site, name in f.vf_targets:
            if site != point or name not in by_id:
                continue
            item = by_id[name]
            out = scope.access[item.entry_id]
            if (not out.dma and not out.coupled and not out.protected and not out.marked and out.loop == f.loop
                    and item.fixed_count == 1 and item.size_bytes == e.size_bytes and (point, "write") in out.vf
                    and min(out.uses) == point and not out.pipeline_alias
                    and item.alias_group in (None, item.entry_id)):
                outputs.append(item)
        if len(outputs) != 1:
            continue
        target, = outputs
        key = target.entry_id
        # Every existing alias of the target must also permit this overwrite.
        peers = [other for other in by_id.values() if other.alias_group == key]
        if any(scope.access[p.entry_id].coupled or scope.access[p.entry_id].dma or scope.access[p.entry_id].protected
               or p.fixed_count != 1 for p in peers):
            continue
        by_id[e.entry_id] = replace(e, alias_group=key)
        by_id[key] = replace(target, alias_group=key, origin="exchange_consumer")
    return tuple(by_id.values())
