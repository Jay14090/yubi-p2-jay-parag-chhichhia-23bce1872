# Market conventions

All conventions are configuration (`config/default.yaml`, section `conventions` and
`ratings`); none is hardcoded. Defaults model Indian corporate bonds.

| Convention | Default | Notes |
|---|---|---|
| Day count | per bond: ACT/ACT-ICMA, ACT/365F, ACT/360, 30/360, 30E/360 | ICMA uses reference periods, so stubs accrue correctly. The fallback for a bond with no day count is ACT/ACT-ICMA; SEBI's day-count circular (2013) prescribes actual/actual with 366-day leap years for listed debt, which is close but not identical: verify before production use |
| Coupon frequency | per bond: 1, 2, 4, 12; 0 for zero coupon | |
| Business-day convention | per bond: following, modified following, preceding, unadjusted | applied to coupon dates |
| Maturity adjustment | preceding | redemption on a holiday moves to the previous working day |
| Calendar | weekends Saturday/Sunday + `data/calendars/in_sample_holidays.csv` | lookup tables, 1950 to 2150 |
| End of month | off | |
| Settlement | T+1 business day | |
| Yield compounding | at the coupon frequency; zero-coupon bonds annually | yield-to-maturity is the compounded yield |
| Prices | clean and dirty per 100 of outstanding face | amortising bonds per outstanding notional |
| Amortisation and step coupons | schedules of (date, fraction) and (date, rate) | |
| Spread | continuously compounded z-spread over the fitted NSS zero curve, bps | |
| Ratings | 18-notch scale AAA to D, agency suffixes normalised; buckets AAA, AA, A, BBB, HY | rating actions take effect from the next trading day; a bond starts at the `old_rating` of its issuer's first action (the master rating only when the issuer has no actions) |
| Trade sizes | notional in rupees; models use crore (1e7) | |
| Dates | ISO dates; timestamps are converted to dates in exchange time; naive timestamps are exchange-local, offset-carrying ones keep their offset | stored as int days since 1970-01-01 |

Ex-coupon periods are not modelled (accrued is never negative); calls and puts are flagged
(`callable`) but valued to maturity. Both are listed as limitations in SUBMISSION.md.
