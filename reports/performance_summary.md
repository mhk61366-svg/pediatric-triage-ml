# Pediatric Risk Triage Tool: Performance Summary

*For clinical and nursing staff. Generated automatically from the project's result files on
2026-12-11.*

## What the tool does

It takes a child's age (0 to 12), sex and the symptoms a nurse ticks, and suggests one of three
risk groups: **High, Moderate or Low**. It also shows how sure it is and the answers that pushed
the result most. **It is decision support only. It is not a diagnosis and must never replace
clinical judgement.**

## How well it worked on children it had never seen

The tool was tested once on 17,366 children that were kept aside and never used for building
it.

- **98.7%** were placed in the correct risk group.
- **High risk is the group that matters most.** Of 2,294 High-Risk children the tool caught
  **2,291** (99.87%). The requirement was at least 92%.
- **3 High-Risk children were missed** (0 placed in Moderate and 3
  in Low). Cases like these are why a nurse's own judgement always comes first.
- **The most common mistake** is mixing up Moderate and Low (95 Moderate children placed
  in Low and 135 Low children placed in Moderate). Both are lower-urgency groups.

High-Risk conditions, one by one (test children):

| Condition | Children | Caught as High risk |
|---|---|---|
| Pneumonia | 606 | 605 (99.8%) |
| Bronchiolitis | 36 | 36 (100.0%) |
| Croup | 344 | 342 (99.4%) |
| Whooping cough | 85 | 85 (100.0%) |
| Epiglottitis | 598 | 598 (100.0%) |
| Anaphylaxis | 625 | 625 (100.0%) |

Bronchiolitis has only 36 test children, so its result is less certain than the others.

## Which model was chosen

Three kinds of model were compared on the same data. All three found nearly all High-Risk
children. The Random Forest was chosen because it separated Moderate from Low best.

| Model | Children sorted into the right group | High-Risk children caught |
|---|---|---|
| Logistic Regression | 96.7% | 2169 of 2171 |
| Random Forest | 98.7% | 2171 of 2171 |
| Linear SVM (calibrated) | 96.2% | 2151 of 2171 |

## Is it fair across children?

Results were compared for girls and boys and for three age groups. The largest difference was
**1.1 percentage points**; the alert level was 5. The lowest High-Risk
detection rate in any group was 100.0% on the comparison data.

| Group | Children | Sorted correctly | High-Risk caught |
|---|---|---|---|
| Sex: F | 8834 | 98.8% | 100.0% |
| Sex: M | 8276 | 98.5% | 100.0% |
| Age: 0-4 | 6782 | 99.1% | 100.0% |
| Age: 5-8 | 4824 | 98.7% | 100.0% |
| Age: 9-12 | 5504 | 98.1% | 100.0% |

## Which answers matter most

| Question | Relative importance |
|---|---|
| Characterize your pain: | 31.2% |
| What color is the rash? | 7.2% |
| Have you noticed a high pitched sound when breathing in? | 5.6% |
| Do you have nasal congestion or a clear runny nose? | 3.9% |
| Do you have any lesions, redness or problems on your skin that you believe are related to the condition you are consulting for? | 3.2% |
| Have you noticed that you produce more saliva than usual? | 2.9% |
| Are your vaccinations up to date? | 2.9% |
| How intense is the pain caused by the rash? | 2.7% |

## Speed

On an ordinary computer (no graphics card) the tool answers in about 37 ms on average and in under 45 ms for 95% of requests; through the web interface the figures are 43 ms and 56 ms. The requirement was 2 seconds, and this includes the explanation of the answer.

## Limits and safe use

- The data is **synthetic** (computer-generated medical records), so the near-perfect scores say
  how well the tool learned those records. Real hospital data would be messier and results lower.
- The Moderate and Low groups follow a provisional rule based on a severity score. A hospital
  would need to confirm them.
- Confidence figures are not calibrated probabilities. A high figure does not guarantee a
  correct group.
- Unticked questions are treated as "not present". Tick everything that applies.
- Always use clinical judgement. Treat a Low result as support, not reassurance.
