# Dataset documentation

Source: original programmatic simulation in `generate_dataset()`, seed 42. There were 750 fictional student profiles, six injected duplicate IDs, deliberately missing fields and two impossible feature values. No personal data were collected.

| Field | Type | Unit / valid range | Meaning |
|---|---|---|---|
| student_id | string | unique anonymous ID | Fictional record key; not a model feature |
| gaming_hours | float | 0–24 h/day | Average time playing video games |
| study_hours | float | 0–24 h/day | Average time studying outside class |
| sleep_hours | float | 0–24 h/day | Average time sleeping |
| academic_score | float | 0–100 percent | Numeric score from a recent academic assessment |

Complete daily habit hours must not sum above 24. Missing predictor values are allowed. The score is required for analysis. Pass flag is derived from score ≥50, not a collected feature. This threshold is an analytical convention rather than an official university pass mark. Descriptive gaming groups are 0–2, >2–4 and >4 hours/day; they are not clinical addiction categories.

## Future survey design (not conducted)

Ask adult participants who consent to answer:
1. Average hours/day playing video games during the last seven days.
2. Average hours/day studying outside timetabled classes during the last seven days.
3. Average hours/night slept during the last seven days.
4. Most recent comparable assessment percentage score.

Use anonymous IDs; avoid names, contact details, and unrelated attributes. Make participation voluntary, follow applicable institutional approval requirements, and describe selection bias and self-report limitations. The template is empty intentionally. Clinical gaming disorder would require a separately validated instrument and appropriate study protocol.
