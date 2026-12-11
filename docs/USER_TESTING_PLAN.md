# 7-day plan: 5-10 real users and useful feedback

Goal: at least 5 people each give 10+ feedback labels, and at least 3 give written comments. Start on the day the deployed app works (target: day 12 of the build; run alongside polish and README work).

## Before day 1 (30 minutes)

- Warm the service; register your own account and run one full flow on your phone.
- Add a short consent line in your invite: "I store the resume text you paste, plus your feedback, for a student project. Ask me to delete it any time."
- Make a tracking sheet: name, channel, invited, signed up, resume parsed, matches run, feedback labels, comment, follow-up.
- Know where deletion lives: removing a user row cascades to profile, resumes, matches and feedback.

## Who to ask

1. Five college peers graduating this year (the best fit: real resumes, real preferences).
2. Three or four juniors or seniors in other branches (tests non-CS resumes).
3. Two or three LinkedIn connections who recently searched for jobs.
4. One mentor or senior who will give blunt criticism.

Aim to invite 15 to get 5-10 completions; expect roughly one in three to finish.

## Daily plan

| Day | Do | Output |
| --- | --- | --- |
| 1 | Invite 5 close friends by personal message. Sit with two of them (call or in person) and watch silently | Two usability notes; fix any blocker the same day |
| 2 | Fix the top 2 blockers. Invite 5 more peers | 3+ signups |
| 3 | Read `/admin`: where do people drop (no resume? no feedback?). Send a nudge to those who signed up but did not give feedback | Drop-off notes |
| 4 | Invite LinkedIn connections and one mentor. Ask 2 users for a 10-minute call | 2 calls booked |
| 5 | Run the calls. Ask them to rate 10 matches aloud and explain why | Quotes and mis-ranked examples |
| 6 | Review every "not relevant" reason. Group causes: wrong role, seniority, location, missing skill, bad explanation. Pick one fix, make a new ranking config, do not edit the old one | One config change with a reason |
| 7 | Re-invite everyone to try the new version. Export results; write the README section "What users told me" | Numbers + 3 quotes + one change made because of feedback |

## Message templates

**Invite (friend):**
"Hi <name>, I built a job-matching tool for my project and need 10 minutes of honest feedback. You paste your resume, it ranks 600 sample jobs and explains why. The jobs are fake, I only want to know if the matches make sense for you. Link: <url>. I store your resume text only for this test and will delete it if you ask."

**Invite (LinkedIn):**
"Hi <name>, I'm a final-year student building a job-matching project and looking for a few people who recently searched for jobs. Could you try it for 10 minutes and tell me where the matches are wrong? <url>. Jobs are synthetic; I'm testing match quality, not applying."

**Nudge (day 3):**
"Thanks for signing up. The part that helps me most is marking each match relevant / partly / not relevant, even for just 10 of them. Takes about 3 minutes."

## Questions to ask on a call

1. Before looking at the scores, which of the top 5 would you actually open? Which not?
2. Was anything in the explanation wrong or unhelpful? Was anything useful?
3. Did the resume review screen get your details right? What did you have to fix?
4. What job did you expect to see that was missing?
5. Would you trust this more or less than a normal job board? Why?

## What to measure

From `/admin`: users with feedback, labels per user, relevant rate and lenient rate, template-fallback rate, p95 latency. From conversations: top 3 causes of "not relevant". Report all of it, including bad numbers; a README that says "relevant rate 54%, main failure: seniority" is stronger than a vague success claim.

## Ethics and hygiene

- Real resumes are personal data. Tell people what you store, keep the database private, never paste a resume into public issues, delete on request.
- Do not use real people's names or details in the public repo; anonymize any persona you add to `personas.json`.
- If someone is a real job seeker, say plainly that the jobs are synthetic so they do not wait for applications that do not exist.
