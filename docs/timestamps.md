# Why so many timestamp ties?

**The ties appear in the raw first log and a second public copy.** Grouping timestamp text before numeric conversion produced the same histogram as pandas. Across 5,055,984 first-log rows, two public copies agreed on every viewer ID, video ID, tab and millisecond timestamp in original row order. The comparison did not include feedback fields.

**Official archive verification remains open.** Zenodo denied the download and the alternate download timed out. The second copy may share an upstream source with the first. Agreement between them cannot establish byte identity with the release. No data correction or model rerun followed.

[Counting rule committed before cross-checking](https://github.com/Tejas-c-0/ReliMarkov/blob/12643657d13d585adfceb08712dd191aecfaea0a/docs/timestamp-protocol.md) · [Aggregate output](results/timestamps.json) · [Implementation](../relimarkov/timestamps.py) · [Tests](../tests/test_timestamps.py)

## What the timestamp means

The [official schema](https://kuairand.com/) labels `time_ms` as a millisecond interaction timestamp. [Gao et al., section 3.2](https://arxiv.org/pdf/2208.08696) describe recommendation lists and how they inserted random videos. Neither description documents how to order records sharing a timestamp. [KuaiRand issue 4](https://github.com/chongminggao/KuaiRand/issues/4) asks whether the timestamp belongs to a request or an exposure. It had no reply when checked.

A **timestamp group** here means all tab-1 records for a single viewer with exactly the same integer `time_ms`. We cannot tell whether these rows formed one request, appeared together, or were watched in any particular order.

## Raw first log

| Tab-1 check | Result |
|---|---:|
| Events | 3,286,302 |
| Viewers | 962 |
| Distinct viewer-time groups | 612,339 |
| Events with a unique timestamp for that viewer | 46,892 (1.43%) |
| Groups of exactly six | 331,323 |
| Events in groups of six | 1,987,938 (60.49%) |
| Largest group | 11 |
| Groups containing any repeated video | 1 |
| Extra occurrences of the same video in that group | 5 |
| Events exactly on a second / minute / hour | 3,434 / 78 / 0 |

Only 78 events fell on a whole minute. The earlier snippet rounds that fraction to 0.00%. Coarse rounding and repeated copies of the same video cannot explain the scale of the ties. The group-size histogram is in the [JSON](results/timestamps.json).

## How much information survives the 30-minute rule?

For this count we restricted the first log to April 8–21, 2022 in UTC+8. That excluded 1,315 tab-1 rows before the study start. The remaining 3,284,987 events formed 612,078 groups. Ordering distinct groups within each viewer gave 611,116 adjacent links. Of those, 57,329 exceeded 30 minutes.

| Source group | Next group | Links within 30 minutes |
|---|---|---:|
| One event | One event | 10,074 |
| One event | Multiple events | 16,830 |
| Multiple events | One event | 24,241 |
| Multiple events | Multiple events | 502,642 |
| **All** | | **553,787** |

The existing item-pair selector returned exactly 10,074 pairs over these same dates. It requires two consecutive singleton groups. Reversing row order inside every tie left all group counts unchanged. The other 543,713 links lack a uniquely identified event at one or both ends. Treating those links as individual next-video examples would invent ordering information.

These counts describe a possible **different prediction target**. A future study could ask about the set of tags in the next timestamp group. It would need its own written scoring rule and controls for group size and popularity. This diagnostic used no validation outcomes and tested no new model.

## Verify a local release archive

With the repository installed, this command checks the [publisher's archive checksum](https://kuairand.com/) and compares the SHA-256 of the first CSV with our recorded digest. It processes the compressed file locally without unpacking data to disk. Only the first standard log member is opened. No feedback or test events are evaluated.

```powershell
python -m relimarkov.timestamps --archive "D:\Downloads\KuaiRand-1K.tar.gz"
```

Use your actual archive path. The archive must match the published MD5 before any member is opened. A result of `"identical_csv": true` establishes first-log byte agreement for that archive. A different digest calls for field-level comparison using both `--first` and `--archive`. A changed line ending can change the digest without changing timestamps.

## Reproduce the public-copy comparison

Use the [pinned study CSV](reproduce.md#exact-inputs-for-the-public-results) and the [KuaiRand-Star 1K events file](https://huggingface.co/datasets/valeriol29/KuaiRand-Star/resolve/1fba3fae4c02cd4dfbf0b7bc90f515507f28e6cb/1k/events/train/0000.parquet). Its [dataset card](https://huggingface.co/datasets/valeriol29/KuaiRand-Star) describes the original row numbers and file ordering. The Parquet file combines periods. The query filters to original source rows 1 through 5,055,984 inclusive, requires each position exactly once and projects only row number plus the four comparison fields. No validation or held-out rows enter the comparison.

```bash
python -m pip install pyarrow==25.0.1
python -m relimarkov.timestamps --first data/log_standard_4_08_to_4_21_1k.csv --star data/0000.parquet
```

Omit `--star` to run the CSV diagnostic without PyArrow. Both runs use the first-log SHA-256 recorded in the project. In the published output, `release_verified` is false because no publisher archive was available. The JSON contains no individual records.
