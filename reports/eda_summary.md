# Customer churn exploratory analysis

Generate the PNG figures locally by running `src/visualize_data.py` from the project folder.

Overall, **1,869 of 7,043 customers (26.5%)** churned. 5,174 stayed.

Figure — Overall churn (`figures/overall_churn.png`).

Each rate is the number who churned divided by the number of customers in that group. Counts are shown alongside percentages.

## Churn by contract type

| Contract | Customers | Churned | Churn rate |
|---|---:|---:|---:|
| Month-to-month | 3,875 | 1,655 | 42.7% |
| One year | 1,473 | 166 | 11.3% |
| Two year | 1,695 | 48 | 2.8% |

Figure — Churn by contract type (`figures/churn_by_contract.png`).

## Churn by tenure (months)

| Tenure group | Customers | Churned | Churn rate |
|---|---:|---:|---:|
| 0–12 | 2,186 | 1,037 | 47.4% |
| 13–24 | 1,024 | 294 | 28.7% |
| 25–36 | 832 | 180 | 21.6% |
| 37–48 | 762 | 145 | 19.0% |
| 49–60 | 832 | 120 | 14.4% |
| 61–72 | 1,407 | 93 | 6.6% |

Figure — Churn by tenure (months) (`figures/churn_by_tenure.png`).

## Churn by monthly charge band

| Monthly charge band | Customers | Churned | Churn rate |
|---|---:|---:|---:|
| Under 35 | 1,731 | 188 | 10.9% |
| 35–under 50 | 563 | 173 | 30.7% |
| 50–under 70 | 1,158 | 234 | 20.2% |
| 70–under 100 | 2,683 | 1,017 | 37.9% |
| 100+ | 908 | 257 | 28.3% |

Figure — Churn by monthly charge band (`figures/churn_by_charges.png`).

## Churn by technical support

| TechSupport | Customers | Churned | Churn rate |
|---|---:|---:|---:|
| No | 3,473 | 1,446 | 41.6% |
| No internet service | 1,526 | 113 | 7.4% |
| Yes | 2,044 | 310 | 15.2% |

Figure — Churn by technical support (`figures/churn_by_support.png`).

## Churn by internet service

| InternetService | Customers | Churned | Churn rate |
|---|---:|---:|---:|
| DSL | 2,421 | 459 | 19.0% |
| Fiber optic | 3,096 | 1,297 | 41.9% |
| No | 1,526 | 113 | 7.4% |

Figure — Churn by internet service (`figures/churn_by_internet.png`).

## Monthly charge distribution

Mean monthly charges were 61.27 for customers who stayed and 74.44 for customers who churned.

Figure — Monthly charge distribution (`figures/monthly_charges_distribution.png`).

## Business interpretation and possible actions

- **Contract**: Month-to-month had the highest observed rate (42.7%, n=3,875), compared with Two year (2.8%, n=1,695). Test renewal or longer-contract offers with eligible customers.

- **Tenure group**: 0–12 had the highest observed rate (47.4%, n=2,186), compared with 61–72 (6.6%, n=1,407). Consider testing early onboarding check-ins.

- **Monthly charge band**: 70–under 100 had the highest observed rate (37.9%, n=2,683), compared with Under 35 (10.9%, n=1,731). Test clearer bill explanations or suitable plan reviews.

- **TechSupport**: No had the highest observed rate (41.6%, n=3,473), compared with No internet service (7.4%, n=1,526). Consider testing an offer of support onboarding.

- **InternetService**: Fiber optic had the highest observed rate (41.9%, n=3,096), compared with No (7.4%, n=1,526). Investigate service experience within the higher-rate group.

## Limitations

These are associations in one dataset. They do not establish that a contract, tenure, charge, support service or internet type causes churn. Groups can differ in other ways, and small groups give less stable rates. The charge bands and tenure groups are descriptive choices. Validate findings on newer data and use controlled experiments to assess whether any proposed action improves retention.
