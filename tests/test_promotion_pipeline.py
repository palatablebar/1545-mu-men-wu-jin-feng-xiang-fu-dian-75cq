from hingepack.pipeline import execute, open_fixture, preview


def sample_records():
    return [dict(row) for row in open_fixture()['records']]


def box(key, cohort, day, received, result_day, outcome, **measurements):
    return {'key': key, 'cohort': cohort, 'day': day, 'received': received, 'revision': 1,
            'result_day': result_day, 'outcome': outcome, 'observed': True, **measurements}


NORMAL = dict(scan_count=18, expected=7, mass_g=933, variant=2, partial=1, scan_repeat=7)
ABNORMAL = dict(scan_count=30, expected=11, mass_g=4444, variant=7, partial=7, scan_repeat=7)


def temp_cohort(*, calibration=True, replay=True, normal=3, abnormal=2):
    records = []
    if calibration:
        for index in range(10):
            day = 44 + index
            source = ABNORMAL if index >= 4 else NORMAL
            records.append(box(f'TC-{index:02d}', '临时接管区', day, day + 1, day + 3,
                               1.0 if index >= 4 else 0.0, **source))
    if replay:
        day = 66
        for index in range(normal):
            records.append(box(f'TN-{index:02d}', '临时接管区', day, day + 1, day + 4, 0.0, **NORMAL))
            day += 1
        for index in range(abnormal):
            records.append(box(f'TA-{index:02d}', '临时接管区', day, day + 1, day + 4, 1.0, **ABNORMAL))
            day += 1
    records.append(box('TL-0', '临时接管区', 90, 90, None, None, **NORMAL))
    records.append(box('TL-1', '临时接管区', 92, 92, None, None, **ABNORMAL))
    return records


def run(extra):
    return execute(sample_records() + extra, 12, 'balanced', as_of=96)


def temp_rows(report):
    return [row for row in report['rows'] if row['zone'] == '临时接管区']


def promotion_row(report):
    return next(row for row in report['promotion'] if row['作业区'] == '临时接管区')


def test_sample_temporary_area_stays_manual():
    report = preview()
    record = promotion_row(report)
    assert record['箱型处置'] == '留人工'
    assert '缺独立回放实绩' in record['转正依据']
    assert all(row['state'] == '人工判读' for row in temp_rows(report))
    assert all(row['reason'] == 'PROMOTION_INSUFFICIENT' for row in temp_rows(report))


def test_promoted_temporary_area_enters_model_dispatch():
    report = run(temp_cohort())
    record = promotion_row(report)
    assert record['箱型处置'] == '已转正'
    assert record['转正依据'].endswith('转正')
    assert record['独立回放正常'] >= 1 and record['独立回放异常'] >= 1
    assert record['校准来源'] == '新区校准'
    states = {row['key']: row['state'] for row in temp_rows(report)}
    assert states['TL-1'] in {'已分派', '候补'}  # high risk enters model dispatch
    # No live box of a promoted area is forced to manual review any more.
    assert '人工判读' not in set(states.values())


def test_temporary_area_without_abnormal_replay_stays_manual():
    report = run(temp_cohort(abnormal=0))
    record = promotion_row(report)
    assert record['箱型处置'] == '留人工' and '缺异常实绩' in record['转正依据']
    assert all(row['state'] == '人工判读' for row in temp_rows(report))


def test_temporary_area_without_replay_stays_manual():
    report = run(temp_cohort(replay=False))
    record = promotion_row(report)
    assert record['箱型处置'] == '留人工' and '缺独立回放' in record['转正依据']


def test_export_lists_promotion_basis_per_box():
    report = run(temp_cohort())
    ledger = [rec for rec in report['sections'][7]['records']
              if rec.get('作业区') == '临时接管区' and '转正依据' in rec]
    assert {rec['单号'] for rec in ledger} == {row['key'] for row in temp_rows(report)}
    for rec in ledger:
        assert rec['箱型处置'] in {'已转正', '留人工'}
        assert rec['转正依据']
        assert rec['当班处置'] and rec['当班原因']


def test_promoted_box_outside_training_neighbourhood_goes_manual():
    far = dict(key='TL-FAR', cohort='临时接管区', day=93, received=93, revision=1,
               result_day=None, outcome=None, observed=True,
               scan_count=36, expected=3, mass_g=5300, variant=10, partial=9, scan_repeat=14)
    report = run(temp_cohort() + [far])
    states = {row['key']: (row['state'], row['reason']) for row in temp_rows(report)}
    assert states['TL-FAR'] == ('人工判读', 'OUT_OF_REFERENCE')
    assert promotion_row(report)['箱型处置'] == '已转正'


def test_late_abnormal_result_is_not_replay_evidence():
    # Abnormal replay outcome arrives after the replay window closes (day 84).
    late = [box(f'TA-{index}', '临时接管区', 70 + index, 90, 90, 1.0, **ABNORMAL) for index in range(2)]
    report = run([rec for rec in temp_cohort(abnormal=0) if rec['key'].startswith(('TC', 'TN', 'TL'))] + late)
    record = promotion_row(report)
    assert record['箱型处置'] == '留人工'
    assert record['迟到实绩排除'] >= 1
    assert record['独立回放异常'] == 0

