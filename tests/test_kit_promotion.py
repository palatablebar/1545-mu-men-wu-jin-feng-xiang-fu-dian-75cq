from dataclasses import dataclass, field

import pytest

from hingepack.kit_promotion.contracts import PromotionPolicy
from hingepack.kit_promotion.service import (
    attention_reasons,
    borrow_calibration,
    plan_promotions,
    replay_evidence,
    validate_by_cohort,
)
from hingepack.kit_evaluation.service import check_point, prepare_verification


@dataclass(frozen=True)
class Box:
    key: str
    cohort: str
    score: float = 0.0
    outcome: float | None = None
    observed: bool = True
    values: tuple[float, ...] = (0.0, 0.0)

    def __post_init__(self):
        if self.outcome is None and self.observed:
            pass


def scored(key, cohort, score, outcome, *, observed=True, values=(0.0, 0.0)):
    return Box(key, cohort, score, outcome, observed, values)


def calibration_block(cohort, *, positive_high=True):
    """Eight confirmed orders whose high scores are abnormal."""
    rows = []
    for index in range(8):
        target = 1.0 if index >= 4 else 0.0
        score = 0.9 + index / 100 if target and positive_high else (0.02 + index / 100)
        rows.append(scored(f'{cohort}-CAL{index}', cohort, score, target))
    return rows


def training_area(cohort, offset):
    return [Box(f'{cohort}-T{index}', cohort, values=(offset + index / 100, index / 100))
            for index in range(4)]


def registrations():
    return training_area('老区甲', 0.0) + training_area('老区乙', 5.0)


def temp_replay(*, abnormal_score=0.95, abnormal_outcome=1.0, normal_outcome=0.0):
    return [
        scored('T-R0', '新区丙', 0.0, normal_outcome),
        scored('T-R1', '新区丙', 0.0, normal_outcome),
        scored('T-R2', '新区丙', abnormal_score, abnormal_outcome),
    ]


def temp_live():
    return [scored('T-L0', '新区丙', 0.0, None), scored('T-L1', '新区丙', 0.97, None)]


def plan_with(calibration_rows, replay, live=None, *, training=None, late=()):
    return plan_promotions(
        training=training or registrations(),
        calibration=calibration_rows,
        replay=replay,
        live=live or temp_live(),
        late_entries=tuple(late),
    )


def test_promotion_needs_both_normal_and_abnormal_replay():
    report = plan_with(calibration_block('新区丙'), temp_replay())
    record = report.by_cohort()['新区丙']
    assert record.promoted and record.state == '已转正'
    assert len(record.replay.normal) == 2 and len(record.replay.abnormal) == 1
    assert record.detected == 1 and record.calibration_source == '新区校准'


def test_missing_abnormal_replay_stays_manual():
    nothing = [scored('T-R0', '新区丙', 0.0, 0.0), scored('T-R1', '新区丙', 0.0, 0.0)]
    record = plan_with(calibration_block('新区丙'), nothing).by_cohort()['新区丙']
    assert not record.promoted and record.state == '留人工'
    assert '缺异常实绩' in record.reason


def test_missing_normal_replay_stays_manual():
    only_abnormal = [scored('T-R0', '新区丙', 0.95, 1.0)]
    record = plan_with(calibration_block('新区丙'), only_abnormal).by_cohort()['新区丙']
    assert not record.promoted and '缺正常实绩' in record.reason


def test_missed_abnormal_keeps_promotion_manual():
    # The abnormal replay falls below the trigger under the shared calibration.
    replay = temp_replay(abnormal_score=0.0)
    record = plan_with(calibration_block('新区丙'), replay).by_cohort()['新区丙']
    assert not record.promoted and '漏检' in record.reason
    assert record.detected == 0


def test_calibration_used_orders_do_not_count_as_replay():
    replay = temp_replay()
    calibration_keys = frozenset({'T-R2'})
    evidence = replay_evidence('新区丙', replay, calibration_keys=calibration_keys)
    assert evidence.abnormal == ()
    assert evidence.reused == 1


def test_late_outcome_is_not_this_shift_evidence():
    replay = temp_replay()
    late = (replay[2],)  # abnormal arrives after the replay window closed
    record = plan_with(calibration_block('新区丙'), replay, late=late).by_cohort()['新区丙']
    assert record.replay.late == 1


def test_censored_replay_does_not_support_promotion():
    replay = [scored('T-R0', '新区丙', 0.0, 0.0), scored('T-R1', '新区丙', 0.97, 1.0, observed=False)]
    evidence = replay_evidence('新区丙', replay)
    assert evidence.abnormal == () and evidence.censored == 1


def test_borrow_takes_nearest_old_area_until_usable():
    calibration = calibration_block('老区甲') + calibration_block('老区乙')
    training = training_area('老区甲', 0.0) + training_area('老区乙', 5.0)
    live = [scored('T-L0', '新区丙', 0.0, None, values=(0.2, 0.1))]
    report = plan_promotions(training=training, calibration=calibration,
                             replay=temp_replay(), live=live)
    record = report.by_cohort()['新区丙']
    assert record.calibration_source == '借用老区近邻箱单'
    assert record.borrowed and all(key.startswith('老区甲') for key in record.borrowed)
    assert record.verification is not None and record.verification.parameters


def test_calibration_insufficient_keeps_manual_even_with_replay():
    empty = []
    record = plan_with(empty, temp_replay()).by_cohort()['新区丙']
    assert not record.promoted and '校准证据不足' in record.reason


def test_replay_and_live_share_one_calibration():
    training = training_area('老区甲', 0.0)
    calibration = calibration_block('老区甲')
    replay = temp_replay()
    live = temp_live()
    report = plan_promotions(training=training, calibration=calibration, replay=replay, live=live)
    record = report.by_cohort()['新区丙']
    fallback = prepare_verification(calibration)
    replay_checked = validate_by_cohort(replay, report, fallback)
    live_checked = validate_by_cohort(live, report, fallback)
    for row, checked in zip((*replay, *live), (*replay_checked, *live_checked), strict=True):
        assert checked.estimate == check_point(row, record.verification).estimate


def test_unpromoted_temp_area_is_manual_even_when_quiet():
    report = plan_with([], temp_replay())
    live = temp_live()
    attention = attention_reasons(live, report, frozenset())
    assert set(attention) == {row.key for row in live}
    assert all(reason[0] == 'PROMOTION_INSUFFICIENT' for reason in attention.values())


def test_promoted_area_only_manual_on_drift():
    training = training_area('老区甲', 0.0)
    report = plan_promotions(training=training, calibration=calibration_block('新区丙'),
                             replay=temp_replay(), live=temp_live())
    live = temp_live()
    quiet = attention_reasons(live, report, frozenset())
    assert quiet == {}
    drifted = attention_reasons(live, report, frozenset({'T-L1'}))
    assert drifted == {'T-L1': ('OUT_OF_REFERENCE', '分布偏移出训练邻域，转人工核对')}


def test_promotion_evidence_is_per_box_and_serializable():
    training = training_area('老区甲', 0.0)
    report = plan_promotions(training=training, calibration=calibration_block('新区丙'),
                             replay=temp_replay(), live=temp_live())
    evidence = report.evidence()
    assert len(evidence) == 1
    row = evidence[0]
    assert row['作业区'] == '新区丙' and row['箱型处置'] == '已转正'
    assert row['独立回放正常'] == 2 and row['独立回放异常'] == 1
    assert row['校准凭证'] and row['校准来源'] == '新区校准'


def test_policy_rejects_impossible_thresholds():
    with pytest.raises(ValueError, match='矛盾'):
        PromotionPolicy(minimum_replay=1, minimum_normal=1, minimum_abnormal=1)
    with pytest.raises(ValueError, match='正'):
        PromotionPolicy(calibration_target=0)
