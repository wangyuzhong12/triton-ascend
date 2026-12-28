"""MultiBuffer and preload share a DMA reservation, never a blanket multiplier."""
from dataclasses import replace

from .model_types import LifeInterval, UnsupportedModelError


def project(scope, entry, source, requested, mixed, schedule, local_only):
    """Return the projected entry and whether it actually uses static prefetch."""
    old_cv, old_ub, old_pre, _ = source
    cv, ub, pre, _ = requested
    active = mixed and cv[0]
    name = entry.entry_id
    facts = scope.access[name]
    count = entry.fixed_count
    interval, = entry.lifetimes
    origin = entry.origin
    preload = False
    # The same destination may serve the pipeline, DMA and prefetch.
    # A selected bank is already materialized. Do not replicate it.
    if not facts.coupled and name not in scope.banks:
        # Only a qualifying static load can prefetch. Pipeline tiles and one-shot exchanges already own storage.
        preloadable = (not scope.standalone_vector and "load" in facts.dma and (not local_only or facts.preload_local)
                       and not (facts.after_exchange and not facts.preload_local and not old_cv[0] and not scope.groups
                                and not scope.cross_groups)
                       and not (schedule and schedule.pipeline_loads and name not in schedule.tile_sizes))
        preload = not active and pre and preloadable
        old_preload = not (mixed and old_cv[0]) and old_pre and preloadable
        static_store = schedule and name in schedule.static_stores
        # A rebuilt static row tile does not inherit the dynamic
        # pipeline's extra DMA bank, even if num_stages is unchanged.
        reset_dma = (schedule and name in schedule.tile_sizes and old_cv[0] and not active and facts.dma == {"load"}
                     and facts.marked and not facts.protected and not entry.alias_group and count == 2 and old_ub == 1)
        # Remove the local prefetch copy only if no alias or protected reader needs it.
        if (name in scope.scope_returns and facts.preload_local and old_pre and not pre and not active and not old_cv[0]
                and count > 1 and not entry.alias_group and not facts.protected):
            count -= 1
            origin = "scope_return"
        # Release an inherited load bank only when the revised schedule proves it is not an explicit pipeline copy.
        release_load = (active and old_cv[0] and not scope.explicit_pipeline_copies and ub == 1 and scope.cross
                        and facts.marked and facts.dma == {"load"} and count == 2 and schedule
                        and ((not scope.banks and schedule.extra) or
                             (schedule.binding == "split" and scope.cross_groups and len(scope.to_l1) > 1))
                        and not facts.protected and not entry.alias_group)
        if ub != old_ub or preload != old_preload or static_store or reset_dma or release_load:
            # A marked non-DMA object needs a known owner before changing depth.
            if facts.marked and not facts.dma and ub != old_ub:
                if name not in scope.scope_returns:
                    raise UnsupportedModelError("unclassified_multibuffer")
                origin = "scope_return"
            if facts.dma:
                # Pipeline DMA may already have the target count
                # even when automatic buffering was disabled.
                realized = mixed and old_cv[0] and scope.cross and count == ub
                expected_counts = (1, old_ub, 2 if old_preload else 1)
                if facts.marked and not (realized or reset_dma or release_load) and count not in expected_counts:
                    raise UnsupportedModelError("unclassified_multiplicity")
                # Only loop transfers or marked objects can rotate. Loop-carried stores already retain their state.
                eligible = facts.marked or (facts.loop and old_ub == 1) or static_store
                if mixed and not schedule and name in scope.carried_stores:
                    eligible = False
                # Preload and multi-buffering can use the same destination, so take the maximum.
                count = max(ub if eligible else 1, 2 if preload else 1)
                if active and scope.cross and facts.marked and not release_load:
                    # An explicit pipeline copy can survive disabling
                    # the automatic multi-buffer pass.
                    count = max(count, entry.fixed_count)
                origin = "dma" if not preload else "preload"
        # Keep the same non-stalling DMA reservation for a realized
        # pipeline buffer even when the automatic setting is unchanged.
        if (scope.cross or scope.to_l1) and facts.marked and facts.dma and origin == "observed":
            origin = "dma"
        # UB-to-L1 transfers must survive until their loop completes.
        if name in scope.to_l1:
            origin = "ub_to_l1"
    # A transfer or a rotating bank remains live across all loop iterations.
    transfer = origin == "ub_to_l1" or ((scope.cross or scope.to_l1) and facts.marked and origin in ("dma", "preload"))
    if facts.loop and (transfer or (count > 1 and origin != "observed")):
        start, end = facts.loop
        interval = LifeInterval(min(start, interval.start), max(end, interval.end))
    return replace(entry, lifetimes=(interval, ), fixed_count=count, origin=origin), preload
