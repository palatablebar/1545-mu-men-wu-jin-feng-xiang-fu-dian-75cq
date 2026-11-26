from dataclasses import dataclass
from hashlib import blake2s


@dataclass(frozen=True, slots=True)
class PromotionPolicy:
    """门槛：新区独立回放须同时出现正常与异常实绩。"""

    minimum_replay: int = 2
    minimum_normal: int = 1
    minimum_abnormal: int = 1
    calibration_target: int = 12

    def __post_init__(self):
        if self.minimum_replay < 1 or self.minimum_normal < 0 or self.minimum_abnormal < 0:
            raise ValueError('转正门槛须为非负计数')
        if self.minimum_normal + self.minimum_abnormal > self.minimum_replay:
            raise ValueError('转正门槛与实绩下限矛盾')
        if self.calibration_target < 1:
            raise ValueError('借用校准单量须为正')

    @classmethod
    def standard(cls):
        return cls()


@dataclass(frozen=True, slots=True)
class ReplayEvidence:
    cohort: str
    normal: tuple[str, ...]
    abnormal: tuple[str, ...]
    late: int = 0
    censored: int = 0
    unlabeled: int = 0
    reused: int = 0

    def __post_init__(self):
        if set(self.normal) & set(self.abnormal):
            raise ValueError('回放实绩不能同时记为正常与异常')
        if self.late < 0 or self.censored < 0 or self.unlabeled < 0 or self.reused < 0:
            raise ValueError('回放证据排除计数须为非负')

    @property
    def total(self):
        return len(self.normal) + len(self.abnormal)

    @property
    def keys(self):
        return tuple(sorted((*self.normal, *self.abnormal)))


def calibration_stamp(verification):
    if verification is None:
        return None
    payload = (verification.method, verification.parameters)
    return blake2s(repr(payload).encode(), digest_size=6).hexdigest()


@dataclass(frozen=True, slots=True)
class PromotionRecord:
    cohort: str
    state: str
    reason: str
    replay: ReplayEvidence
    calibration_source: str
    verification: object = None
    borrowed: tuple[str, ...] = ()
    detected: int = 0

    def __post_init__(self):
        if self.state not in {'已转正', '留人工'}:
            raise ValueError('转正状态不可用')
        if self.state == '已转正' and (self.verification is None or not self.verification.parameters):
            raise ValueError('缺少可用校准不能转正')
        if self.detected < 0:
            raise ValueError('异常回放命中数须为非负')

    @property
    def promoted(self):
        return self.state == '已转正'

    @property
    def calibration_stamp(self):
        return calibration_stamp(self.verification)

    def evidence(self):
        return {
            '作业区': self.cohort,
            '箱型处置': self.state,
            '转正依据': self.reason,
            '独立回放正常': len(self.replay.normal),
            '独立回放异常': len(self.replay.abnormal),
            '独立回放正常单号': list(self.replay.normal),
            '独立回放异常单号': list(self.replay.abnormal),
            '迟到实绩排除': self.replay.late,
            '右截尾排除': self.replay.censored,
            '校准复用排除': self.replay.reused,
            '未定实绩排除': self.replay.unlabeled,
            '校准来源': self.calibration_source,
            '校准单量': None if self.verification is None else self.verification.size,
            '借用校准单': len(self.borrowed),
            '借用校准单号': list(self.borrowed),
            '校准凭证': self.calibration_stamp,
            '异常回放命中': self.detected,
        }


@dataclass(frozen=True, slots=True)
class PromotionAssessment:
    records: tuple[PromotionRecord, ...]

    def by_cohort(self):
        return {record.cohort: record for record in self.records}

    def promoted_cohorts(self):
        return frozenset(record.cohort for record in self.records if record.promoted)

    def evidence(self):
        return [record.evidence() for record in sorted(self.records, key=lambda record: record.cohort)]
