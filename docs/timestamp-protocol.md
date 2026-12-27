# First-log timestamp verification rule

**Scope.** This follow-up starts after the initial histogram on the [study mirror](reproduce.md#exact-inputs-for-the-public-results). That histogram is already known. Freeze this rule before comparing sources or counting candidate group transitions. No ranking, fitting, validation queries or May 4–8 outcomes enter this check. Any later work on April 30–May 3 remains exploratory.

## Which checks count as verification?

1. For direct release verification, compare the KuaiRand-1K archive with the [publisher's archive checksum](https://kuairand.com/) (MD5 `6b0b9c8222d67fcd4c676218edca3f1f`). Read only the first standard log member, `KuaiRand-1K/data/log_standard_4_08_to_4_21_1k.csv`. Report its SHA-256 and compare it with the pinned study CSV. A matching archive checksum is a distribution integrity check, not a guarantee of authenticity.
2. If direct verification is unavailable, compare the study CSV with a separately published [KuaiRand-Star conversion](https://huggingface.co/datasets/valeriol29/KuaiRand-Star/tree/1fba3fae4c02cd4dfbf0b7bc90f515507f28e6cb). Restrict the 1K events table by its documented original row index, 1 through 5,055,984 inclusive, before comparison. Project only that index and the four fields below. Require each original row number exactly once. No outcome columns. This check can corroborate a mirror. It cannot certify the official archive or establish independence of the two copies.
3. Compare integer values of `user_id`, `video_id`, `tab` and `time_ms` by original row across **all tabs**. Report mismatches by field and by row. Distinguish byte equality from parsed field equality. On disagreement, stop before making any modeling changes and investigate source or ordering differences. Only a verified release discrepancy warrants a data correction.

## Counting rules

Use the entire first CSV for exact agreement with the original snippet. Also report the part inside the study window from April 8 at 00:00 UTC+8 up to April 22 at 00:00 exclusive. Keep tab 1, all plays and exact integer milliseconds. Compare pandas counts to grouping raw CSV text by viewer and unrounded timestamp. Report group-size counts, events in singleton groups, exact second/minute/hour alignment and repeated videos within a viewer-time group. Never infer within-group order from file position.

For a descriptive feasibility count on that first-log window only, sort distinct timestamps per viewer. Count adjacent timestamp groups with a strictly positive gap of at most 30 minutes. Partition those links by whether each endpoint contains one row or several. Check that links with two singletons agree with the published item-pair rule applied to the same window. Verify that permuting rows within a tie leaves all group counts unchanged. Report counts only. Call these timestamp groups until the meaning of the clock is established.

Do not change the existing model, choose weights, or evaluate a new target from this diagnostic. Any future experiment needs its own written protocol.
