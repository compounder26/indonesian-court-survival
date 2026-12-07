"""Independent numerical checks for held-out prognostic-index PH diagnostics."""
import numpy as np
import pytest

from court_survival.presentation.proportional_hazards import risk_terms, fit_index, analyse_index, logtime_test


def sample():
    rng = np.random.default_rng(902)
    z = rng.normal(size=600)
    event = rng.random(600) < .7
    time = rng.integers(1, 50, 600).astype(float)
    court = np.repeat(np.arange(60), 10)
    return z, time, event, court


def test_breslow_likelihood_score_information_and_cluster_covariance_match_statsmodels():
    PHReg=pytest.importorskip('statsmodels.duration.hazard_regression').PHReg
    z, time, event, court = sample()
    native = PHReg(time, z[:, None], status=event, ties="breslow")
    for beta in (-.2, 0., .3):
        r = risk_terms(z, time, event, beta)
        np.testing.assert_allclose(r["loglike"], native.loglike(np.array([beta])), atol=1e-10)
        np.testing.assert_allclose(r["score"], native.score(np.array([beta]))[0], atol=1e-10)
        np.testing.assert_allclose(r["information"], -native.hessian(np.array([beta]))[0, 0], atol=1e-10)
        np.testing.assert_allclose(r["case_score"].sum(), r["score"], atol=1e-10)
    fitted = native.fit(groups=court, disp=False)
    ours = fit_index(z, time, event, court, 60)
    np.testing.assert_allclose(ours["beta"], fitted.params[0], atol=1e-8)
    np.testing.assert_allclose(ours["se"] ** 2 * 59 / 60, fitted.cov_params()[0, 0], rtol=1e-8)


def test_window_fits_match_explicit_left_truncated_partial_likelihood():
    PHReg=pytest.importorskip('statsmodels.duration.hazard_regression').PHReg
    z, time, event, court = sample()
    lower, upper = 15., 30.
    take = time > lower
    end = np.minimum(time[take], upper)
    native = PHReg(end, z[take, None], status=event[take] & (time[take] <= upper),
                   entry=np.full(take.sum(), lower), ties="breslow").fit(disp=False)
    ours = fit_index(z[take], end-lower, event[take] & (time[take] <= upper), court[take], 60)
    np.testing.assert_allclose(ours["beta"], native.params[0], atol=1e-8)


def test_time_interaction_score_and_nuisance_projection_against_expanded_native_model():
    PHReg=pytest.importorskip('statsmodels.duration.hazard_regression').PHReg
    z, time, event, court = sample()
    fitted = fit_index(z, time, event, court, 60)
    g_mean = np.log1p(time[event]).mean()
    g_sd = np.log1p(time[event]).std()
    # Start/stop rows encode g(t)*index at every event time, not g(T_i)*index.
    # PHReg includes entry-time equality in a risk set. Half-day entries avoid
    # double counting adjacent rows at integer event times.
    rows = [(i, t-.5, t, event[i] and time[i] == t)
            for i in range(len(z)) for t in range(1, int(time[i])+1)]
    i, start, stop, observed = np.array(rows).T
    i = i.astype(int)
    exog = np.column_stack([z[i], z[i]*(np.log1p(stop)-g_mean)/g_sd])
    native = PHReg(stop, exog, status=observed, entry=start, ties="breslow")
    theta = np.array([fitted["beta"], 0.])
    native_score = native.score(theta)
    native_information = -native.hessian(theta)
    eps = 1e-5
    finite_difference = (native.loglike(theta+[0, eps])-native.loglike(theta-[0, eps]))/(2*eps)
    np.testing.assert_allclose(native_score[1], finite_difference, rtol=1e-7)
    # The efficient cross-information must agree with the independently built design.
    r = fitted["terms"]
    event_g = (np.log1p(r["time"])-g_mean)/g_sd
    raw_score = np.sum(r["event"]*event_g*(r["z"]-r["mean"][r["group"]]))
    np.testing.assert_allclose(raw_score, native_score[1], atol=1e-9)
    starts = np.r_[0, 1+np.flatnonzero(np.diff(r["time"]))]
    g = (np.log1p(r["time"][starts])-g_mean)/g_sd
    np.testing.assert_allclose(np.dot(r["d"]*r["variance"], g), native_information[0, 1], atol=1e-9)
    result = logtime_test(fitted, court, 60)
    assert 0 <= result["p"] <= 1 and result["df"] == 1


def test_detects_known_time_varying_effect_without_refitting_original_predictor():
    rng = np.random.default_rng(19)
    n = 10000
    z = rng.normal(size=n)
    u = -np.log(rng.random(n))
    first = .025 * np.exp(1.2*z)
    time = np.where(u <= 15*first, u/first, 15+(u-15*first)/(.025*np.exp(-.6*z)))
    censor = rng.uniform(30, 100, n)
    event = time <= censor
    result = analyse_index(z, np.minimum(time, censor), event, np.arange(n) % 100)
    assert result["short_term"]["p"] < 1e-8
    assert result["bins"][0]["beta"] > .8
    assert result["bins"][1]["beta"] < -.3
    assert result["later_to_early_hr_ratio_high"] < 1


def test_constant_ph_simulation_and_administrative_boundary():
    rng = np.random.default_rng(133)
    n = 20000
    z = rng.normal(size=n)
    failure = rng.exponential(size=n)/(.025*np.exp(.5*z))
    censor = rng.uniform(30, 180, n)
    result = analyse_index(z, np.minimum(failure, censor), failure <= censor, np.arange(n) % 100)
    assert abs(result["bins"][0]["beta"] - .5) < .1
    assert abs(result["bins"][1]["beta"] - .5) < .1
    assert result["primary"]["p"] > .01
    z, time, event, court = sample()
    # An event at the administrative endpoint is retained, not censored.
    assert ((event & (time <= 30)) & (time == 30)).sum() > 0


def test_primary_90_day_omnibus_detects_variation_after_30_days():
    rng = np.random.default_rng(118)
    n = 16000
    z = rng.normal(size=n)
    u = -np.log(rng.random(n))
    early = .012 * np.exp(.4*z)
    late = .012 * np.exp(-.9*z)
    failure = np.where(u <= 30*early, u/early, 30+(u-30*early)/late)
    result = analyse_index(z, np.minimum(failure, 150), failure <= 150, np.arange(n) % 100)
    assert result['primary']['horizon'] == 90
    assert result['primary']['status'] == 'estimable'
    assert result['primary']['df'] == 3
    assert result['primary']['p'] < 1e-10
    assert result['short_term']['p'] > .01
    assert result['short_term']['horizon'] == 30


def test_unsupported_90_day_primary_is_not_relabelled_as_a_shorter_test():
    z, time, event, court = sample()
    result = analyse_index(z, time, event, court, min_events=10, min_risk=20, min_courts=10)
    assert result['primary']['horizon'] == 90
    assert result['primary']['status'] == 'unsupported'
    assert result['primary']['supported_horizon'] == 60
    assert 'p' not in result['primary'] and 'q' not in result['primary']
    assert result['short_term']['status'] == 'estimable'
    assert result['followup']['horizon'] == 60
    assert result['support']['status'] == 'partial'


def test_diagnostic_model_selection_includes_both_arms_at_explicit_90_day_window():
    from court_survival.pooled.training import planned_tasks, directory_for
    from court_survival.presentation.proportional_hazards import diagnostic_tasks
    tasks = diagnostic_tasks(planned_tasks())
    assert len(tasks) == 9
    assert {(t[1], t[4]) for t in tasks} == {
        (0, 'context'), (15, 'context'), (15, 'process'), (30, 'context'),
        (30, 'process'), (45, 'context'), (45, 'process'), (60, 'context'), (60, 'process')}
    assert all(t[5] == 90 and directory_for(t).name == 'window_90' for t in tasks)


def test_index_bh_retains_nine_model_family_without_assigning_unsupported_q():
    from court_survival.presentation.proportional_hazards import adjust_index_tests
    records = [dict(primary=dict(status='estimable', p=.01)),
               dict(primary=dict(status='estimable', p=.04))]
    records += [dict(primary=dict(status='unsupported')) for _ in range(7)]
    adjust_index_tests(records, windows=('primary',))
    assert records[0]['primary']['q'] == pytest.approx(.09)
    assert records[1]['primary']['q'] == pytest.approx(.18)
    assert all('q' not in r['primary'] for r in records[2:])


def test_notebook_summary_and_figures_preserve_both_arm_keys_and_unsupported_primary(monkeypatch, tmp_path):
    import matplotlib
    matplotlib.use('Agg',force=True)
    import copy
    import IPython.display
    from court_survival.presentation import proportional_hazards as ph
    z, time, event, court = sample()
    base = analyse_index(z, time, event, court, min_events=10, min_risk=20, min_courts=10)
    records = []
    for day, arms in [(0, ['context'])]+[(d, ['context', 'process']) for d in (15, 30, 45, 60)]:
        for arm in arms:
            record = copy.deepcopy(base)
            record.update(origin_days=day,arm=arm,specification='full',tuning_window_days=90,
                          model_key=f'day{day}/{arm}/window90',encoded_predictors=1)
            records.append(record)
    ph.adjust_index_tests(records)
    receipt = dict(results=records)
    (tmp_path/'outputs/figures').mkdir(parents=True)
    (tmp_path/'outputs/expanded_pooled').mkdir(parents=True)
    monkeypatch.setattr(ph, 'ROOT', tmp_path)
    monkeypatch.setattr(ph, 'saved_diagnostics', lambda window: receipt)
    figures = []
    monkeypatch.setattr(IPython.display, 'display', figures.append)
    summary = ph.notebook_proportional_hazards(window=90)
    assert len(summary) == 9 and summary['arm'].eq('process').sum() == 4
    assert summary['primary_status'].eq('unsupported').all()
    assert summary['primary_q'].isna().all()
    assert summary['tuning_window_days'].eq(90).all()
    assert len(figures) == 2
    titles = [ax.get_title() for ax in figures[0].axes]
    assert any('Day 15' in title and 'context' in title for title in titles)
    assert any('Day 15' in title and 'process' in title for title in titles)
