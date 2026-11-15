# Do synthetic rows copy several fields from one original row?

**Question.** Could the gap to the public top 3 (+0.0028) come from a signal the public stacks lack: train/test
rows that copy several fields from one original (labelled) row, so that row's label leaks real information?
Exact full-row copies were already ruled out (reports/public_work_2026-11-14.md, section 6), and so were
single-value lookups (studies/eda_deep).

**Method** (`probe.py`). For each pair of the 6 high-cardinality columns, the share of train rows whose (a, b)
value pair occurs together in one original row, against the same share after shuffling b within the original
data (chance co-occurrence).

**Result.** Ratios are 0.97–1.05 for 12 of the 15 pairs. The rest are 1.14–1.24 (hours × velocity, amount ×
balance, distance × balance), which reflects ordinary correlation between those columns, at tiny match rates.
The generator does not copy multi-field fragments of original rows. **No row-copy signal; nothing to build.**
