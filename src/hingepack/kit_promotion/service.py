from collections import defaultdict
from math import fsum

from ..bench_recount.contracts import RISK_CUTOFF
from ..kit_evaluation.service import check_point, prepare_verification
from .contracts import (
    PromotionAssessment,
    PromotionPolicy,
    PromotionRecord,
    ReplayEvidence,
)

CONFIRMED = (0.0, 1.0)


def is_confirmed(row):
    return bool(row.observed) and row.outcome is not None and row.outcome in CONFIRMED


def cohort_centroids(rows):
    grouped = defaultdict(list)
    for row in rows:
        if getattr(row, 'values', None) is None:
            continue
        grouped[row.cohort].append(tuple(row.values))
    return {cohort: tuple(fsum(column) / len(values) for column in zip(*values, strict=True))
            for cohort, values in grouped.items()}


def neighbor_cohorts(cohort, centroids, order):
    origin = centroids.get(cohort)
    candidates = [name for name in order if name != cohort]
    if origin is None:
        return candidates

    def distance(name):
        anchor = centroids.get(name)
        if anchor is None:
            return (float('inf'), name)
        return (fsum(abs(left - right) for left, right in zip(origin, anchor, strict=True)), name)

    return sorted(candidates, key=distance)


def _usable(verification):
    return verification is not None and bool(verification.parameters)


def borrow_calibration(cohort, calibration, *, centroids, registered, target,
                       calibration_keys=frozenset()):
    """Own calibration orders first, then the nearest old area's box orders.

    Borrowing is minimal: only enough of the nearest neighbour's confirmed
    orders are taken to make the calibrator usable, capped at ``target``.
    """
    own = sorted((row for row in calibration if row.cohort == cohort and is_confirmed(row)
                  and row.key not in calibration_keys), key=lambda item: item.key)
    chosen = list(own)
    borrowed = []
    if _usable(prepare_verification(chosen)) or len(chosen) >= target:
        return chosen, borrowed
    order = sorted(registered)
    for name in neighbor_cohorts(cohort, centroids, order):
        for row in sorted((item for item in calibration if item.cohort == name and is_confirmed(item)
                           and item.key not in calibration_keys), key=lambda item: item.key):
            if len(chosen) >= target:
                return chosen, borrowed
            chosen.append(row)
            borrowed.append(row.key)
            if _usable(prepare_verification(chosen)):
                return chosen, borrowed
    return chosen, borrowed


def replay_evidence(cohort, replay, *, calibration_keys=frozenset(), late_count=0):
    """Collect only the temporary area's own independent replay outcomes.

    Box orders used to fit calibration (``calibration_keys``) never count toward
    promotion evidence. Late outcomes are counted from ``late_count`` because the
    window builder has already dropped them from the replay fold.
    """
    normal = []
    abnormal = []
    censored = 0
    unlabeled = 0
    reused = 0
    for row in replay:
        if row.cohort != cohort:
            continue
        if row.key in calibration_keys:
            reused += 1
            continue
        if not row.observed:
            censored += 1
            continue
        if row.outcome is None or row.outcome not in CONFIRMED:
            unlabeled += 1
            continue
        (abnormal if row.outcome == 1 else normal).append(row.key)
    return ReplayEvidence(cohort, tuple(sorted(normal)), tuple(sorted(abnormal)),
                          late=late_count, censored=censored, unlabeled=unlabeled, reused=reused)


def _reason(replay, verification, missed, policy=None):
    policy = policy or PromotionPolicy.standard()
    if replay.total == 0:
        return '缺独立回放实绩，留人工'
    if len(replay.normal) < policy.minimum_normal:
        return '缺正常实绩，留人工'
    if len(replay.abnormal) < policy.minimum_abnormal:
        return '缺异常实绩，留人工'
    if replay.total < policy.minimum_replay:
        return '独立回放实绩不足，留人工'
    if verification is None or not verification.parameters:
        return '校准证据不足，留人工'
    if missed:
        return '异常回放漏检，留人工'
    return '独立回放正常与异常实绩齐全，转正'


def plan_promotions(*, training, calibration, replay, live, policy=None,
                    threshold=RISK_CUTOFF, late_entries=(), centroids=None):
    """Decide which temporary areas may enter model dispatch.

    A temporary area is promoted only when its own independent replay shows both
    normal and abnormal outcomes, its calibration is usable (own or borrowed from
    the nearest registered areas), and every abnormal replay is caught. Records
    whose result arrived late never count as shift evidence.
    """
    policy = policy or PromotionPolicy.standard()
    registered = tuple(sorted({row.cohort for row in training}))
    registered_set = set(registered)
    candidates = tuple(sorted({row.cohort for row in live} - registered_set))
    if centroids is None:
        centroids = cohort_centroids([*training, *calibration, *live])
    calibration_keys = frozenset(row.key for row in calibration)
    late_by_cohort = defaultdict(int)
    for entry in late_entries:
        late_by_cohort[entry.cohort] += 1

    records = []
    for cohort in candidates:
        pairs, borrowed = borrow_calibration(
            cohort, calibration, centroids=centroids, registered=registered_set,
            target=policy.calibration_target)
        verification = prepare_verification(pairs)
        evidence = replay_evidence(cohort, replay, calibration_keys=calibration_keys,
                                   late_count=late_by_cohort[cohort])
        missed = []
        if verification.parameters:
            for row in replay:
                if row.cohort == cohort and row.key in evidence.abnormal:
                    if check_point(row, verification).estimate < threshold:
                        missed.append(row.key)
        reason = _reason(evidence, verification, missed, policy)
        promoted = reason.startswith('独立回放') and bool(verification.parameters)
        records.append(PromotionRecord(
            cohort=cohort,
            state='已转正' if promoted else '留人工',
            reason=reason,
            replay=evidence,
            calibration_source='新区校准' if not borrowed else '借用老区近邻箱单',
            verification=verification,
            borrowed=tuple(sorted(borrowed)),
            detected=len(evidence.abnormal) - len(missed),
        ))
    return PromotionAssessment(tuple(records))


def validate_by_cohort(scored, promotion, fallback):
    """Replay and live checks share the same cohort calibration object."""
    anchors = promotion.by_cohort()
    checked = []
    for row in scored:
        record = anchors.get(row.cohort)
        anchor = record.verification if record is not None and record.promoted else fallback
        checked.append(check_point(row, anchor))
    return tuple(checked)


def attention_reasons(scored, promotion, domain):
    """Map keys that must go to manual review, honouring promotion state.

    Every live box of an un-promoted temporary area stays manual; a promoted
    area is manual only when its box drifts outside the training neighbourhood.
    """
    states = promotion.by_cohort()
    reasons = {}
    for row in scored:
        record = states.get(row.cohort)
        if record is not None and not record.promoted:
            reasons[row.key] = ('PROMOTION_INSUFFICIENT', '箱型缺独立回放或校准证据，需人工核对原始单据')
        elif row.key in domain:
            reasons[row.key] = ('OUT_OF_REFERENCE', '分布偏移出训练邻域，转人工核对')
    return reasons


def _in_replay(record, rule):
    return rule.replay.begin <= record.day < rule.replay.end


def evidence_exclusions(records, rule, as_of):
    """Replay/live outcomes that arrived after their cutoff are not shift evidence.

    Replay-window records are already removed from the replay fold when their
    result is late; they are counted here so the export can show why.
    """
    late = []
    for record in records:
        arrived = record.result_day
        if _in_replay(record, rule):
            if arrived is not None and (record.received >= rule.replay.end or arrived >= rule.replay.end):
                late.append(record)
        elif record.day in rule.live:
            if arrived is not None and arrived > as_of:
                late.append(record)
    return tuple(sorted(late, key=lambda item: (item.cohort, item.key)))


__all__ = (
    'plan_promotions',
    'replay_evidence',
    'validate_by_cohort',
    'attention_reasons',
    'evidence_exclusions',
    'cohort_centroids',
    'borrow_calibration',
    'is_confirmed',
)
