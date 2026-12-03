# AI assistance audit log

This project was built with an AI coding assistant (Claude Code). Every time the assistant
produced something wrong that a test, the QuantLib oracle, a type check, a statistical test
or a review caught, the incident is recorded here when it happened: what was generated, the
symptom, the root cause, the fix, and the commit that fixed it. Only real incidents appear.

| # | Phase | Caught by | Summary | Fix commit |
|---|-------|-----------|---------|------------|
| 1 | 2 pricing | QuantLib oracle (`test_end_of_month_parity`) | End-of-month schedule rule written from memory of older QuantLib: intermediate dates snapped to the last business day of the month | 42cffaa |
| 2 | 2 pricing | QuantLib oracle (same test, next Hypothesis example) | Short-stub reference start computed as `adjust(end - tenor)`, ignoring the end-of-month rule | 42cffaa |

## Incident details

### 1. End-of-month rule snapped to the last business day

- **Generated:** in `generate_schedule`, when the maturity was a business month end, every
  intermediate date was set to the calendar's last business day of its month
  (`calendar.end_of_month(d)`).
- **Symptom:** Hypothesis found a 2027-01-31 (Sunday) maturity, quarterly, `following`. The
  price matched at `y = 0` (times do not matter there) but Macaulay duration differed from
  QuantLib by 0.0085 years. The intermediate date was 2026-01-30 in Lantern and 2026-02-02 in
  QuantLib.
- **Root cause:** QuantLib 1.44 moves intermediate dates to the *calendar* month end and then
  applies the business-day convention (`following` turns 2026-01-31 into 2026-02-02). The
  assistant had reproduced an older rule from memory without checking it.
- **Fix:** probed QuantLib directly across seven maturity/convention combinations to pin down
  the actual rule, then implemented it. A unit test with a hand-checked schedule now
  documents the behaviour. Caught before the schedule module was first committed.

### 2. Stub reference period ignored the end-of-month rule

- **Generated:** the notional start of an irregular first coupon was `adjust(end - tenor)`.
- **Symptom:** after fix 1, the next failing example (maturity 2034-01-31, zero coupon
  disguised as a fixed bond with a stub) had reference start 2032-02-02 in Lantern and
  2032-01-30 in QuantLib, which shifted accrued interest and discount times.
- **Root cause:** QuantLib's fixed-rate leg uses calendar advancement, which honours the
  end-of-month flag: a month-end period end maps to the last business day of the target
  month.
- **Fix:** `stub_reference_start` now takes the end-of-month flag and follows calendar
  advancement semantics.
