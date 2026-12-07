# Retained court filing cohort aggregates

These tables summarize all **405,370** unique first-instance filings retained at day 0 in the Indonesian Court Survival Study. They include **337,693** observed judgments and **67,677** right-censored filings. The unit is a filing. Multiple filings can come from one underlying dispute.

| Court type | Meaning | Day-zero filings |
| --- | --- | ---: |
| PA | Pengadilan Agama (religious courts) | 281,069 |
| PN | Pengadilan Negeri (general courts) | 117,943 |
| MS | Mahkamah Syar’iyah (Aceh sharia courts) | 6,358 |
| Total | | 405,370 |

## Files

- [Filings by court type and registration period](filings_by_court_type_and_period.csv) reports the 405,370 day-zero filings once each. Each row gives the court type, inclusive registration-period bounds, total filings, observed judgments, and right-censored filings. The periods are January–June 2026 and July–14 October 2026. The second is a partial-year interval ending at the study cutoff. The smallest published judgment or censoring count is 50. Raw judgment shares depend on the time available to observe a judgment, which tends to be shorter for later registrations.
- [Retained filings by checkpoint and court type](checkpoints_by_court_type.csv) counts eligible filings at days 0, 15, 30, 45, and 60 after registration. The same filing can appear at multiple checkpoints. The five checkpoints contain 799,348 filing–checkpoint observations in total.

Dates use the Jakarta civil calendar. The event is the first admissible recorded judgment for the filing. A filing is right-censored at its accepted follow-up bound when a judgment is unobserved. Day-zero eligibility requires observed baseline context and positive follow-up. Positive checkpoints also apply the study’s process-predictor availability rules. The tables describe the retained study cohort.

The figures were derived from the verified replication tables and reconciled to the study’s saved cohort inventory. The public tables contain grouped counts. Exact filing and checkpoint records are maintained locally for authorized replication.

## Citation

Cite [the versioned aggregate data release](https://github.com/compounder26/indonesian-court-survival/releases/tag/aggregate-data-v1.0.0) when using these tables. Cite the [software release](https://github.com/compounder26/indonesian-court-survival/releases/tag/v1.0.0) for the analysis implementation.
