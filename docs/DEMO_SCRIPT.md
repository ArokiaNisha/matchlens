# Demo video script (about 3 minutes)

Record the deployed URL. Warm the service first. Use a realistic fresher resume.

| Time | Screen | Say |
| --- | --- | --- |
| 0:00 | Landing page | "Job lists rarely say why a job ranks where it does. MatchLens shows its work, and checks every claim." |
| 0:15 | Paste resume → "Extract my details" | "The resume is parsed with an LLM into a validated schema. If the model fails, a rule-based parser takes over." |
| 0:35 | Review screen | "Green means the value appears in the resume. Amber means check it. Grey means not found, so I fill it in. My corrections are stored per field." |
| 1:00 | Click Find matches | "Hard constraints like work authorization are SQL filters. Candidates come from vector and keyword search, fused with Reciprocal Rank Fusion, then reranked." |
| 1:20 | Result card, expand "Why this rank?" | "Score, fit chips, skills I have and lack. The breakdown shows each feature's contribution. The explanation cites evidence IDs." |
| 1:50 | Admin → dashboard | "p50/p95 latency per stage, cost per request, template fallback rate, feedback relevance." |
| 2:10 | Admin → compare runs | "Same frozen dataset, two ranking configs, paired bootstrap confidence intervals. It says 'inconclusive' when the data cannot tell." |
| 2:40 | Terminal: run the unit tests for the verifier | "Invented skills, unknown IDs and made-up numbers are rejected, and the user still gets a verified template." |
| 2:55 | Close | "Code, tests and evaluation protocol are in the repo." |

Record a 20-second GIF of steps 0:35-1:50 for the README.
