"""DynamicCV owns the mapping between logical slots and physical UB entries."""
from dataclasses import replace

from .model_types import LifeInterval, MemoryEntry, UnsupportedModelError


def changes(scope, old_cv, cv, mixed, schedule):
    """Without a new schedule, only change fully mapped slot families."""
    # A vector-only kernel has no cross-core schedule. Changing route, outer
    # loop or GM staging on a mixed kernel requires a new TTAdapter layout.
    active = mixed and cv[0]
    if mixed and cv[0] != old_cv[0] and schedule is None:
        raise UnsupportedModelError("cv_route_dependency")
    if active and not schedule and cv[-1] != old_cv[-1]:
        raise UnsupportedModelError("outer_loop_schedule")
    if active and not schedule and cv[3] != old_cv[3]:
        raise UnsupportedModelError("gm_staging_dependency")
    change_vec = active and not schedule and cv[1] != old_cv[1]
    change_cross = active and not schedule and cv[2] != old_cv[2]
    # A partial selector mapping would duplicate or drop an observed bank.
    if change_vec and (not scope.selects or set(scope.selects) != scope.banks
                       or any(len(g) != old_cv[1] for g in scope.groups)):
        raise UnsupportedModelError("vector_slot_mapping")
    # Every coupled operand must map to a known exchange slot.
    if change_cross and (not scope.cross or any(a.coupled and k not in scope.cross for k, a in scope.access.items())):
        raise UnsupportedModelError("cross_slot_mapping")

    return change_vec, change_cross


def project(scope, entry, old_cv, cv, changes, schedule):
    """Return the bank representative, or None when another entry owns it."""
    name = entry.entry_id
    # Replacement banks are emitted once after walking the baseline entries.
    if schedule and name in schedule.replaced:
        return None
    change_vec, change_cross = changes
    count = entry.fixed_count
    interval, = entry.lifetimes
    origin = "observed"
    # Rotating selectors materialize separate banks. Collapse the group to
    # one representative with a union lifetime before applying its new depth.
    if change_vec and name in scope.selects:
        group = scope.selects[name]
        if name != min(group):
            return None
        members = [e.lifetimes[0] for e in scope.entries if e.entry_id in group]
        interval = LifeInterval(min(i.start for i in members), max(i.end for i in members))
        count, origin = cv[1], "vector_select"
    elif change_cross and name in scope.cross:
        # Aliased or noncanonical counts cannot be scaled from a slot number.
        if count != old_cv[2] or entry.alias_group:
            raise UnsupportedModelError("cross_slot_multiplicity")
        count, origin = cv[2], "cross_slot"
    return replace(entry, lifetimes=(interval, ), fixed_count=count, origin=origin)


def apply_schedule(schedule, scope, entries, requested, reserve_vf):
    """Rebuild mapped slots, transferred slices and layout-specific scratch."""
    _, ub, preload, _ = requested
    lifetime = (LifeInterval(0, max(e.lifetimes[0].end for e in scope.entries)), )
    result = []
    for entry in entries:
        # A collapsed bank has one owner. Only load destinations keep DMA depth.
        if entry.entry_id in schedule.single:
            copies = max(ub, 2 if preload else 1) if entry.entry_id in schedule.static_loads else 1
            entry = replace(entry, fixed_count=copies, lifetimes=lifetime, origin="collapsed_cv_bank")
        # The resized selector has to cover every old bank lifetime.
        if entry.entry_id in schedule.resized:
            copies, group = schedule.resized[entry.entry_id]
            intervals = [e.lifetimes[0] for e in scope.entries if e.entry_id in group]
            union = LifeInterval(min(i.start for i in intervals), max(i.end for i in intervals))
            entry = replace(entry, fixed_count=copies, lifetimes=(union, ), origin="vector_select")
        # Row splitting changes each physical tile, not the number of slots.
        if entry.entry_id in schedule.tile_sizes:
            entry = replace(entry, size_bytes=schedule.tile_sizes[entry.entry_id], origin="subblock_" + entry.origin)
        result.append(entry)
    # New banks have no baseline live interval. Reserve the full scope.
    for index, bank in enumerate(schedule.extra):
        origin = "alternate_cross" if bank.axis == 2 else "alternate_vector"
        result.append(
            MemoryEntry(f"cv_bank_{index}", bank.size, lifetime, bank.alignment, multiplicity_kind="fixed",
                        fixed_count=bank.copies, origin=origin))
    scratch = dict(schedule.scratch)
    # When all banks collapse, use the static peak instead of counting them twice.
    if schedule.static_live and not schedule.tile_sizes and not reserve_vf:
        live, exchange = schedule.static_live
        dma = sum(e.size_bytes * (ub - 1) for e in scope.entries if scope.access[e.entry_id].dma and (
            scope.access[e.entry_id].marked or e.entry_id in schedule.static_stores))
        # The two pipelines can share the same transfer reservation.
        scratch = {"static_tensor_live": live, "static_transfer": max(dma, exchange if preload else 0)}
        result = []
    # Keep separately proven static prefetch scratch when the graph survives.
    elif preload:
        scratch["static_prefetch"] = schedule.static_prefetch
    # An unresolved partition needs its own fan-out reservation.
    if reserve_vf:
        scratch["vf_fanout"] = schedule.vf_reserve
    for name, size in scratch.items():
        if size:
            result.append(
                MemoryEntry(name, size, lifetime, scope.alignment, multiplicity_kind="fixed", fixed_count=1,
                            origin=name))
    return tuple(result)
