"""Retained training availability from dated, selected process sources."""


def load_counts(path):
    """Read the report's complete-training table without optional HTML engines."""
    from pathlib import Path
    import pandas as pd
    from bs4 import BeautifulSoup
    table = BeautifulSoup(Path(path).read_text('utf-8'), 'html.parser').select_one('#complete-training-counts')
    columns = [cell.get_text() for cell in table.select('thead th')]
    rows = [[int(cell.get_text().replace(',', '')) for cell in row.select('th,td')]
            for row in table.select('tbody tr')]
    return pd.DataFrame(rows, columns=columns)


def refresh_design(path=None):
    """Restore cohort/split/distribution views around the availability figures."""
    import re
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from court_survival.runtime import ROOT
    from court_survival.pooled.training import expanded_config
    from court_survival.pooled.display import load_cohorts, plot_image

    path = ROOT/'outputs/feature_availability.html' if path is None else Path(path)
    outcomes, rows, _, _ = load_cohorts(expanded_config())
    unique = rows.drop_duplicates('case_id')
    assert rows.groupby('case_id').partition.nunique().eq(1).all()
    order = ['train', 'tune', 'test']
    labels = ['Training', 'Validation', 'Test']
    colors = ['#2166ac', '#c97818', '#18846c']
    split = unique.groupby('partition').size().reindex(order, fill_value=0)
    inventory = pd.read_csv(ROOT/'outputs/expanded_pooled/cohort_inventory.csv')
    assert inventory.scope.eq('complete_case').all()
    counts = rows.groupby(['origin_days', 'partition']).size().unstack(fill_value=0).reindex(columns=order)
    assert np.array_equal(counts.to_numpy(), inventory.sort_values('origin_days')[['n_train','n_tune','n_test']].to_numpy())
    cards = [(f'{len(unique):,}', 'Total model cases · context-complete at day 0'),
             (f'{len(outcomes):,}', 'Retained at a checkpoint 15–60'),
             *[(f'{int(split[p]):,}', label) for p, label in zip(order, labels)]]
    cards_html = '<div class="cohort-cards">'+''.join(f'<div><strong>{n}</strong><span>{label}</span></div>' for n,label in cards)+'</div>'

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), layout='constrained')
    axes[0].pie(split, labels=[f'{label}\n{int(split[p]):,}' for p,label in zip(order,labels)],
                colors=colors, autopct='%1.1f%%', startangle=90, wedgeprops={'width':.38, 'edgecolor':'white'})
    axes[0].set_title('Unique retained model cases · frozen split')
    bottom = np.zeros(len(counts))
    for partition,label,color in zip(order,labels,colors):
        axes[1].bar(counts.index.astype(str), counts[partition], bottom=bottom, color=color, label=label)
        bottom += counts[partition].to_numpy()
    axes[1].set(xlabel='Model checkpoint (day)', ylabel='Retained cases', title='Actual counts at every model checkpoint')
    axes[1].legend(frameon=False)
    split_plot = plot_image(fig, 'Retained-cohort train, validation and test counts and checkpoint totals', 'complete-case-splits')

    def composition(field, index):
        return pd.crosstab(unique[field].fillna('Unknown'), unique.partition).reindex(index=index, columns=order, fill_value=0)

    court_counts = composition('court_type', sorted(unique.court_type.unique()))
    # Category aggregation is display-only; fitted encodings retain every level.
    classification = unique.case_classification.fillna('Unknown')
    top = classification.value_counts().head(12).index
    displayed = classification.where(classification.isin(top), 'Other classifications (display only)')
    class_counts = pd.crosstab(displayed, unique.partition).reindex(columns=order, fill_value=0)
    class_counts = class_counts.loc[class_counts.sum(axis=1).sort_values().index]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout='constrained')
    for ax, frame, title in [(axes[0], court_counts, 'Court-type distribution within each split'),
                              (axes[1], class_counts, 'Classification distribution within each split')]:
        fractions = frame.div(split, axis=1) * 100
        positions = np.arange(len(frame))
        for i,(partition,label,color) in enumerate(zip(order,labels,colors)):
            ax.barh(positions+(i-1)*.24, fractions[partition], height=.22, color=color, label=label)
        ax.set(yticks=positions, yticklabels=frame.index, xlabel='Percent of cases in that split', title=title)
        ax.tick_params(axis='y',labelsize=8)
        ax.legend(frameon=False,fontsize=8)
    distribution_plot = plot_image(fig, 'Court-type and classification distributions of retained cases in the frozen training, validation and test splits', 'complete-case-distributions')

    display_counts = counts.rename(columns=dict(zip(order,labels))).reset_index().rename(columns={'origin_days':'Day'})
    display_counts.insert(1, 'Retained cases', counts.sum(axis=1).to_numpy())
    display_counts['Development (train + validation)'] = (counts.train + counts.tune).to_numpy()
    display_counts['Scored test'] = inventory.sort_values('origin_days').n_test_evaluation.to_numpy()
    tables = '<div class="table-wrap">'+display_counts.to_html(index=False, border=0, table_id='complete-case-split-counts', formatters={c:lambda value:f'{int(value):,}' for c in display_counts if c!='Day'})+'</div>'
    court_table = court_counts.rename(columns=dict(zip(order,labels))).reset_index()
    section = ('<section id="complete-case-cohort"><h2>Retained-cohort population and data split</h2>'+cards_html+
        '<p>The total counts each filing once across model checkpoints 0, 15, 30, 45 and 60. Day 0 requires observed context only; days 15–60 require observed context and non-stage predictors, allowing unknown setting delay or judge count when observed before the endpoint or when the filing is pending/censored. PTUN and DILMIL are excluded. Future values never replace earlier unknowns. The smaller positive-checkpoint total counts unique filings retained at any day 15–60. This is a retrospectively selected cohort. A filing keeps its frozen assignment at every checkpoint.</p>'+split_plot+
        '<h3>How training, validation and testing are used</h3><p>The original allocation targets 70% training, 15% validation and 15% test. Training fits candidate models and selects features; validation selects tuning settings. The selected model is refitted on training plus validation (development), then evaluated on the held-out test subset with supported follow-up and represented fitting courts. The table shows actual retained-cohort counts, including the scored test subset.</p>'+tables+
        '<h3>Maintaining the distribution</h3><p>The frozen allocation stratifies filing metadata by court type and classification, grouping rare labels only for allocation. Retained-cohort filtering retains these assignments. It can change the resulting proportions; these charts show the actual distributions after filtering, without reshuffling cases.</p>'+distribution_plot+
        '<details><summary>Retained-cohort court-type counts by split</summary>'+court_table.to_html(index=False,border=0)+'</details></section>')
    document = path.read_text('utf-8')
    if 'name="viewport"' not in document:
        document = document.replace('</head>', '<meta name="viewport" content="width=device-width,initial-scale=1"></head>', 1)
    document = re.sub(r'<section id="complete-case-cohort">.*?</section>', '', document, flags=re.S)
    document = document.replace('<table id="complete-training-counts">', '<h2 id="availability-counts">Retained training cases at every five-day checkpoint</h2><p>This table and the figures below use the same retention policy as the models, with actual missingness before encoding. Counts differ from the context-only day-0 population; a dash means no retained cases.</p><table id="complete-training-counts">', 1) if 'id="availability-counts"' not in document else document
    marker = '<h2 id="availability-counts">'
    document = document.replace(marker, section+marker, 1)
    document = re.sub(r'(?<!<div class="table-wrap">)(<table id="complete-training-counts">.*?</table>)', r'<div class="table-wrap">\1</div>', document, count=1, flags=re.S)
    css = '''body{font:15px/1.6 system-ui,sans-serif;color:#20302b;background:#faf9f5;margin:0 auto;max-width:1440px;padding:0 24px 40px}h1,h2,h3{line-height:1.25;color:#163a30}h1{font-size:34px;margin-top:32px}h2{margin-top:36px}p{max-width:1100px}.cohort-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin:24px 0}.cohort-cards>div{padding:18px;background:white;border:1px solid #ddd8ca;border-radius:10px}.cohort-cards strong{font-size:29px;display:block}.cohort-cards span{font-size:13px;color:#56675f}figure{margin:22px 0}figure img{width:100%;max-width:1200px;height:auto}table{border-collapse:collapse;background:white;white-space:nowrap;font-size:13px}th,td{padding:9px 12px;border:1px solid #dedbd1;text-align:right}th:first-child,td:first-child{text-align:left}.table-wrap{overflow:auto}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:20px;margin-top:26px}main img{width:100%;height:auto;background:white;border:1px solid #dedbd1;border-radius:8px}details{margin:20px 0;overflow-x:auto}'''
    document = re.sub(r'<style>.*?</style>',lambda _: '<style>'+css+'</style>',document,count=1,flags=re.S)
    path.write_text(document,encoding='utf-8')
    return path


def build_report():
    from pathlib import Path
    from collections import defaultdict
    from datetime import timedelta
    from io import BytesIO
    import base64
    import html
    import os
    import sys
    import time

    from court_survival.runtime import ROOT, configure_environment, load_pooled_config
    configure_environment()
    STUDY = SOURCE = ROOT
    cfg = load_pooled_config()

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from court_survival.data.construction import records
    from court_survival.features.temporal import as_day, reconstruct_features

    DAYS = tuple(range(5, 61, 5))
    COURTS = ("MS", "PA", "PN")
    from court_survival.pooled.training import expanded_config
    expanded = expanded_config()
    cfg = expanded
    from court_survival.pooled.cohort import classify_cohort, load_availability, STAGES, evidence_column
    evidence, evidence_receipt = load_availability(cfg)
    evidence = evidence.set_index('case_id')
    CONTEXT = expanded["features"]["context"]
    PROCESS = expanded["features"]["process"]
    FEATURE_LABELS = {
        "all_ledger_income_idr_to_date": "Ledger inflow",
        "all_ledger_outflow_idr_to_date": "Ledger outflow",
        "all_ledger_transaction_count_to_date": "Ledger transactions",
        "earliest_day_recorded_judge_count": "Earliest recorded judge count",
        "first_hearing_setting_delay_days": "First setting delay (sensitivity)",
        "history_event_count_to_date": "History entries",
        "past_scheduled_hearing_day_count": "Distinct hearing days",
        "past_scheduled_hearing_row_count": "Hearing entries (sensitivity)",
    }
    FIELDS = tuple(FEATURE_LABELS)
    DATE_FIELDS = {
        "cost_transactions": "transaction_date",
        "history_events": "event_date",
        "hearing_schedule": "scheduled_date",
        "judge_appointments": "appointment_date",
        "first_hearing_settings": "setting_date",
    }
    ANALYSIS = SOURCE / cfg["analysis_dir"]
    EXTRACTED = SOURCE / "data/extracted"
    OUTPUT = STUDY / "outputs/feature_availability.html"
    chunks = sorted(ANALYSIS.glob("*/outcomes.parquet"))
    assert chunks, "Prepared outcome chunks are required"
    partition = pd.read_parquet(SOURCE / cfg["partition_manifest"],
                                columns=["case_id", "partition"])
    assert partition.case_id.is_unique and partition.case_id.notna().all()
    training_ids = set(partition.loc[partition.partition.eq("train"), "case_id"])
    cap = as_day(cfg["study_end"])
    print(f"{len(chunks)} prepared chunks; days {DAYS}; output: {OUTPUT}")


    def chunk_availability(outcome_path):
        """Only aggregate counts survive this call; no case-level export is made."""
        columns = ["case_id", "court_type", "population_group", "partition",
                   "registration_date", "endpoint_date", "duration_days",
                   "model_eligible", "outcome_eligible", "event_observed", "court_name", "case_classification", "province", "court_class"]
        outcomes = pd.read_parquet(outcome_path, columns=columns)
        assert outcomes.case_id.is_unique
        assert outcomes.partition.eq("train").equals(outcomes.case_id.isin(training_ids))
        eligible = outcomes.loc[
            outcomes.case_id.isin(training_ids)
            & outcomes.outcome_eligible.eq(True)
            & outcomes.model_eligible.eq(True)
            & outcomes.duration_days.gt(min(DAYS))
            & outcomes.court_type.isin(COURTS)
        ]
        counts = np.zeros((len(DAYS), len(COURTS)), dtype=np.int64)
        missing_counts = np.zeros((len(DAYS), len(FIELDS), len(COURTS)), dtype=np.int64)
        if eligible.empty:
            return counts, missing_counts
        assert eligible.population_group.eq(eligible.court_type + "|first_instance").all()
        ids = set(eligible.case_id)
        manifest = pd.read_parquet(outcome_path.parent / "source_manifest.parquet",
                                  columns=["case_id", "table", "source_id", "observed_at"])
        chosen_by_case = defaultdict(dict)
        for row in records(manifest.loc[manifest.case_id.isin(ids)]):
            assert row["table"] not in chosen_by_case[row["case_id"]]
            chosen_by_case[row["case_id"]][row["table"]] = (
                {"source_id": row["source_id"], "observed_at": row["observed_at"]}
                if row["source_id"] is not None else None)
        selected_by_case = defaultdict(lambda: defaultdict(list))
        raw = EXTRACTED / outcome_path.parent.name
        for table in DATE_FIELDS:
            frame = pd.read_parquet(raw / f"{table}.parquet")
            for row in records(frame.loc[frame.case_id.isin(ids)]):
                chosen = chosen_by_case[row["case_id"]].get(table)
                if chosen and row["source_id"] == chosen["source_id"]:
                    selected_by_case[row["case_id"]][table].append(row)
        observations = []
        for outcome in records(eligible):
            cid = outcome["case_id"]
            registration = as_day(outcome["registration_date"])
            assert registration is not None
            context = {field: outcome.get(field) for field in CONTEXT}
            context["province"] = cfg.get("province_overrides", {}).get(outcome["court_name"], context["province"])
            if any(pd.isna(context[field]) for field in CONTEXT):
                continue
            for day_index, day in enumerate(DAYS):
                if outcome["duration_days"] <= day or registration + timedelta(days=day) >= cap:
                    continue
                values = reconstruct_features(
                    registration, day, selected_by_case[cid], chosen_by_case[cid],
                    endpoint_date=outcome["endpoint_date"])
                assert not values["post_endpoint_features_blocked"]
                observations.append(dict(context, **{field: values[field] for field in PROCESS},
                    case_id=cid, origin_days=day, court_type=outcome['court_type'],
                    event=outcome['event_observed'],
                    **{evidence_column(f): bool(evidence.loc[cid, evidence_column(f)]) for f in STAGES}))
        if observations:
            frame = pd.DataFrame(observations)
            frame = frame.loc[classify_cohort(frame, cfg).retained]
            for (day, court), group in frame.groupby(['origin_days', 'court_type']):
                day_index, court_index = DAYS.index(day), COURTS.index(court)
                counts[day_index, court_index] = len(group)
                missing_counts[day_index, :, court_index] = group[list(FIELDS)].isna().sum().to_numpy()
        return counts, missing_counts


    started = time.monotonic()
    case_counts = np.zeros((len(DAYS), len(COURTS)), dtype=np.int64)
    missing_counts = np.zeros((len(DAYS), len(FIELDS), len(COURTS)), dtype=np.int64)
    for number, outcome_path in enumerate(chunks, 1):
        chunk_counts, chunk_missing = chunk_availability(outcome_path)
        case_counts += chunk_counts
        missing_counts += chunk_missing
        if number == 1 or number % 50 == 0 or number == len(chunks):
            print(f"Processed {number}/{len(chunks)} chunks in {time.monotonic()-started:.1f}s",
                  flush=True)


    assert (missing_counts >= 0).all() and (missing_counts <= case_counts[:, None, :]).all()
    missing_fraction = np.divide(missing_counts, case_counts[:, None, :], out=np.full(missing_counts.shape, np.nan), where=case_counts[:, None, :] > 0)
    fixed_indices = [i for i, field in enumerate(FIELDS) if field not in STAGES]
    assert not missing_counts[:, fixed_indices, :].any(), "Retained non-stage predictors must be observed"
    # Independently reconstructed daily training counts must match model inputs.
    inventory = pd.read_csv(STUDY/'outputs/expanded_pooled/cohort_inventory.csv').set_index('origin_days')
    for day in (15, 30, 45, 60):
        assert int(case_counts[DAYS.index(day)].sum()) == int(inventory.loc[day, 'n_train'])


    print(pd.DataFrame(case_counts, index=pd.Index(DAYS, name="Day"), columns=COURTS).to_string(), flush=True)


    # Generate the plot images. The final cell exports these same bytes to HTML.
    plot_images = []
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
    for day_index, day in enumerate(DAYS):
        matrix = missing_fraction[day_index]
        fig, ax = plt.subplots(figsize=(10, 6.25))
        fig.subplots_adjust(left=.315, right=.86, bottom=.105, top=.78)
        image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set(xticks=range(len(COURTS)), xticklabels=COURTS,
               yticks=range(len(FIELDS)), yticklabels=list(FEATURE_LABELS.values()))
        ax.set_title(f"Retained-cohort training feature availability at day {day}", pad=58, fontsize=15)
        count_axis = ax.secondary_xaxis("top")
        count_axis.set_xticks(range(len(COURTS)),
                             [f"n = {n:,}" for n in case_counts[day_index]])
        count_axis.tick_params(axis="x", length=0, pad=8, labelsize=10)
        count_axis.set_xlabel("Retained training cases (rows)", labelpad=10, fontsize=10)
        for feature_index in range(len(FIELDS)):
            for court_index in range(len(COURTS)):
                value = matrix[feature_index, court_index]
                missing_n = int(missing_counts[day_index, feature_index, court_index])
                ax.text(court_index, feature_index, f"{value:.3%}\n({missing_n:,} missing)" if np.isfinite(value) else "—", ha="center", va="center",
                        color="white" if np.isfinite(value) and value > .6 else "#0f172a", fontsize=9)
        color_ax = fig.add_axes([.895, .105, .022, .675])
        fig.colorbar(image, cax=color_ax, label="Fraction missing")
        fig.text(.315, .035, "Cells: percent missing and number missing. Top: retained training rows; dash means no cases.",
                 fontsize=8, color="#475569")
        buffer = BytesIO()
        fig.savefig(buffer, format="png", dpi=140, facecolor="white")
        plt.close(fig)
        png = buffer.getvalue()

        encoded = base64.b64encode(png).decode("ascii")
        alt = html.escape(f"Retained-cohort training feature availability at day {day}; fraction missing by court type")
        plot_images.append(f'<img src="data:image/png;base64,{encoded}" alt="{alt}" '
                           f'width="1400" height="875" style="display:block;max-width:100%;height:auto">')


    # Export the checkpoint counts and images generated above.
    rows = []
    for day, counts in zip(DAYS, case_counts):
        rows.append("<tr><th>" + str(day) + "</th>" + "".join(f"<td>{n:,}</td>" for n in counts) + "</tr>")
    table = '<table id="complete-training-counts"><thead><tr><th>Day</th>' + "".join(f"<th>{html.escape(c)}</th>" for c in COURTS) + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    import json
    from court_survival.runtime import sha256
    provenance = dict(policy=cfg['cohort_later'], populations=COURTS, days=DAYS, fields=FIELDS,
        config_sha256=sha256(ROOT/'config/expanded_pooled.json'),
        generator_sha256=sha256(Path(__file__)),
        stage_availability_data_sha256=evidence_receipt['data_sha256'],
        stage_availability_receipt_sha256=sha256(ROOT/'data/predictor_availability.receipt.json'),
        model_cohort_inventory_sha256=sha256(ROOT/'outputs/expanded_pooled/cohort_inventory.csv'),
        training_counts_reconciled=True, missing_counts=missing_counts.tolist(), case_counts=case_counts.tolist())
    document = "<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Retained training feature availability</title><style>body{font:15px system-ui;margin:2em}table{border-collapse:collapse}td,th{padding:.4em;border:1px solid #ccc}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:1em}img{width:100%}</style></head><body><h1>Retained training feature availability</h1><p>Counts use the revised retained cohort. Missing stage predictors remain unknown at the checkpoint; figures show their actual missingness before fitting-only encoding. PTUN and DILMIL are excluded. A dash means no retained cases. Cases can appear at more than one checkpoint.</p>" + table + "<main>" + "".join(plot_images) + "</main><script type='application/json' id='provenance'>" + json.dumps(provenance, allow_nan=False).replace('<', '\\u003c') + "</script></body></html>"
    from court_survival.presentation.navigation import add_reading_navigation
    OUTPUT.write_text(add_reading_navigation(document, OUTPUT.name), encoding="utf-8")
    print(f"Wrote {OUTPUT}")

    return refresh_design(OUTPUT)
