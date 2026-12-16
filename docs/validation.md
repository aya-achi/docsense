# Validation of the LLM output

Step 4 of the DocSense AI pipeline: check the fields returned by the LLM with a Pydantic schema before they leave the
service. **A value is accepted or rejected, never corrected**: guessing a "better" value would be a new way of inventing.

Code: `src/docsense/validate/schema.py`. Measure: `scripts/measure_validation.py`, on the predictions saved in steps 5 and 6.
No model is run again.

## Result of the validation

For each field, `CheckedField` holds:

- `value`: the validated value in a standard form, or `null`;
- `raw`: what the LLM wrote;
- `status`: `ok`, `absent` (null, empty, missing key, or an answer that is not valid JSON) or `rejected`;
- `reason`: why the value was rejected.

`CheckedReceipt` holds the 4 fields and `needs_review`, true when one field is not `ok`: a person must look at the
receipt.

## Rules

| field | accepted, and returned as | rejected when |
|---|---|---|
| company, address | text with at least one letter or digit, spaces normalized | no letter and no digit |
| date | exactly one real calendar date, as `YYYY-MM-DD` | no valid date (a time alone, text, `19/88/2017`), several dates, year out of range |
| total | an amount above zero with at most 2 decimals, as `33.90` without currency | negative, zero, more than 2 decimals, other text (`27. a`) |

### Date

- The date is read with the same function as the evaluation (`dates_in`, step 4), so validation and evaluation agree on
  what a date is. Accepted forms: `25/12/2018`, `25-12-18`, `25.12.18`, `14/MAY/2017`, `11 Apr 2018`, `2018-12-25`,
  `20180304`, with or without a time after the date (the time is ignored).
- **Day before month.** SROIE receipts come from Malaysia, where dates are written day first: `03/04/2018` is the 3rd of
  April. Month first is used only when day first is impossible (`12/25/2018`). For a service used in a country that
  writes the month first, this rule would be wrong for every day up to the 12th.
- **Years from 2000 to the current day.** A receipt cannot come from the future. The lower limit matches the two-digit
  years, which are read as 20xx, and the receipts printed by cash registers. It is the rule of the regex baseline of
  step 5, fixed before this measure. The current day is a parameter, so that the tests do not depend on the clock.
- A time alone (`18:09`) is rejected: it is a common answer of the LLM when the date is unreadable.

### Total

`RM 33,90` and `33.90` give `33.90`, `1,193.00` gives `1193.00`. A comma followed by 3 digits separates thousands, a
comma or a point followed by 1 or 2 digits is the decimal mark. The currency accepted before the amount is `RM`, `MYR`
or `$`.

## Protocol

1. Rules tuned by looking at **validation only**, with examples of rejected values (below).
2. Rules frozen, tests written, then applied **once** to test. The script refuses a second run on test.
3. Measured for the fine-tuned model (step 6) and for the few-shot baseline (step 5).

To measure the effect of the rules only, an accepted value is scored as the LLM wrote it, and a rejected value counts as no
value. A separate check confirms that the standard form (ISO date, total without currency) never changes whether a value is
right: 0 changes on validation and on test, for both models.

**The validation cannot increase the accuracy**: a rejected value becomes no value. It can only lower it, if it rejects a
right value. What it can improve is the accuracy of the values it lets through, and the share of invented values.

The OCR text needed for "absent from the OCR text" was read from the private dataset, text columns only (0.61 MB),
and kept locally in `data/`, which is not in Git.

## Validation (61 receipts): what the rules reject

| model | field | rejected | of which wrong | of which right |
|---|---|---|---|---|
| few-shot | date | 14 | 14 | 0 |
| fine-tuned | date | 1 | 1 | 0 |

No company, address or total is rejected on validation, for either model.

Rejected dates of few-shot: `3-1708032`, `18:09`, `171012018`, `42/01/2018`, `Date Ot`, `19:15`, `20:19: 60`,
`19/88/2017`, `2020-02-31`, `2011-0025`, `1@/05/2017`, `O1- “Ob amg 18: at: 08`, `05: 23PH 568248 Q5-05~18`, `12/480`.
These are the unreadable dates of the baseline error analysis: times, OCR noise, impossible days or months. The
fine-tuned model writes only one such value (`42/01/2018`): it already answers null when it cannot read.

**A rule considered and not adopted.** The 61 annotated totals of validation all have 2 decimals, and the only 2
predicted totals without decimals (`331500` and `21005`, few-shot) are wrong. Requiring exactly 2 decimals would have rejected
them. The rule stays "at most 2 decimals", as specified: 2 cases on 61 receipts prove little, and an amount such as
`12` is a valid amount.

## Test (361 receipts, rules applied once)

| model | field | rejected | of which wrong | of which right |
|---|---|---|---|---|
| few-shot | date | 67 | 67 | 0 |
| few-shot | total | 5 | 4 | 1 |
| fine-tuned | date | 2 | 2 | 0 |

No other value is rejected.

| model | field | accuracy | accuracy when answered | no value | absent from the OCR text and wrong |
|---|---|---|---|---|---|
| few-shot | date | 70.1% -> 70.1% | 73.3% -> 91.0% | 4.4% -> 23.0% | 3.8% -> 3.6% |
| few-shot | total | 65.4% -> 65.1% | 68.6% -> 69.3% | 4.7% -> 6.1% | 6.1% -> 5.9% |
| fine-tuned | date | 72.3% -> 72.3% | 92.9% -> 93.5% | 22.2% -> 22.7% | 1.8% -> 1.8% |
| fine-tuned | total | 71.2% -> 71.2% | 87.4% -> 87.4% | 18.6% -> 18.6% | 1.0% -> 1.0% |

Company and address are unchanged (nothing rejected). The rates of the last column are shares of the given values: for
the few-shot dates, 13 out of 345 before, 10 out of 278 after.

| model | receipts with needs_review | all 4 fields correct (before -> after) |
|---|---|---|
| few-shot | 24.1% (87) | 20.2% -> 20.2% |
| fine-tuned | 31.6% (114) | 35.5% -> 35.5% |

### Analysis

- **For the baseline, the date rule does most of the work**: 67 wrong dates rejected and no right one, so the accuracy
  of the given dates goes from 73.3% to 91.0%, close to the 92.9% of the fine-tuned model. The validation gets from simple
  rules much of the reliability that the fine-tuning learned.
- **For the fine-tuned model, the rules change almost nothing**: 2 dates rejected, no total. The model already answers
  null instead of writing a time or OCR noise (step 6). This confirms on test what validation showed.
- **One right value was lost**: a few-shot total rejected on test was right (accuracy 65.4% to 65.1%). Following the
  protocol, the test examples are not read, so its cause is not known.
- **needs_review is higher for the fine-tuned model** (31.6% against 24.1%), because it leaves more fields empty. It is the
  same trade-off as in step 6: fewer wrong values accepted, more receipts for a person.
- **The rules cannot see a well-formed wrong value**: a real date that is not the date of the receipt (`03/07/2018` for
  `15/09/2017`), or a wrong amount with 2 decimals.

## Limits

- The rules check the form of a value, not whether it is the right one. Comparing a value with the OCR text, for example,
  would be another kind of rule and is not done here.
- Company and address have weak rules: none of them was rejected.
- Day before month is an assumption for Malaysia.
- The upper limit of the dates is the day of the check: a receipt read years later is still accepted, and a wrong clock
  would change the result.
- The validation was measured on 61 + 361 receipts from the same dataset as the training.

## Reproduce

```bash
python scripts/measure_validation.py --split validation
python scripts/measure_validation.py --split test   # once
```

The first run reads the text columns of the private dataset, with a read token in `.env` (`HF_TOKEN`).
