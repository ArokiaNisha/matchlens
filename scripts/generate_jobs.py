"""Generate a reproducible synthetic job corpus -> data/jobs.seed.jsonl

    python scripts/generate_jobs.py --n 600 --seed 7

Synthetic on purpose: no scraping or terms-of-service risk, and a fixed seed makes every
evaluation reproducible. Text is template-composed from per-role sentence banks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import date, timedelta
from pathlib import Path

REFERENCE_DATE = date(2026, 12, 1)

FAMILIES = {
    "backend": dict(
        titles=["Backend Engineer", "Software Engineer - Backend", "Python Developer", "API Engineer", "Java Backend Developer"],
        req=["python", "java", "node.js", "fastapi", "django", "flask", "spring boot", "postgresql", "mysql", "rest apis", "microservices", "docker", "redis", "sql", "git"],
        nice=["kafka", "kubernetes", "aws", "graphql", "system design", "ci/cd", "mongodb", "rabbitmq"],
        duties=["Design and build REST APIs used by web and mobile clients", "Model data and write efficient queries", "Own services end to end, from design to on-call", "Improve reliability, latency and test coverage of core services", "Review code and mentor teammates on API design", "Integrate payment, messaging and notification providers"],
        mult=1.0),
    "frontend": dict(
        titles=["Frontend Engineer", "React Developer", "UI Engineer", "Software Engineer - Web"],
        req=["javascript", "typescript", "react", "html", "css", "redux", "next.js", "tailwind", "git", "rest apis", "vue", "angular"],
        nice=["figma", "graphql", "ci/cd", "aws", "node.js"],
        duties=["Build responsive, accessible interfaces from design specs", "Own component libraries and design-system adoption", "Improve page performance and Core Web Vitals", "Work with designers and backend engineers to ship features", "Write unit and end-to-end tests for UI flows", "Debug production issues across browsers and devices"],
        mult=0.95),
    "fullstack": dict(
        titles=["Full Stack Developer", "Software Engineer - Full Stack", "Full Stack Engineer"],
        req=["javascript", "typescript", "react", "node.js", "express", "postgresql", "mongodb", "rest apis", "docker", "git", "sql"],
        nice=["aws", "graphql", "redis", "next.js", "ci/cd", "kubernetes"],
        duties=["Ship features across the React frontend and Node APIs", "Design database schemas and write migrations", "Set up CI pipelines and deployment for small services", "Turn product ideas into working prototypes quickly", "Instrument features and act on usage data", "Keep the codebase tidy with tests and reviews"],
        mult=1.0),
    "data_analyst": dict(
        titles=["Data Analyst", "Business Analyst - Data", "Product Analyst", "BI Analyst"],
        req=["sql", "excel", "python", "pandas", "tableau", "power bi", "statistics", "data visualization"],
        nice=["etl", "airflow", "numpy", "dbt", "data modeling"],
        duties=["Answer business questions with SQL and clear dashboards", "Define and track product and growth metrics", "Automate recurring reports and data quality checks", "Run A/B test analysis and present findings", "Partner with stakeholders to scope analyses", "Document metrics so teams use one definition"],
        mult=0.8),
    "data_scientist": dict(
        titles=["Data Scientist", "Applied Scientist", "Associate Data Scientist"],
        req=["python", "pandas", "numpy", "scikit-learn", "machine learning", "statistics", "sql", "data visualization"],
        nice=["pytorch", "tensorflow", "spark", "nlp", "mlops", "deep learning"],
        duties=["Build and evaluate predictive models for core product problems", "Design experiments and interpret results with stakeholders", "Engineer features from event and transaction data", "Productionise models together with engineers", "Monitor model drift and retrain on a schedule", "Communicate trade-offs to non-technical teams"],
        mult=1.15),
    "ml_engineer": dict(
        titles=["Machine Learning Engineer", "ML Engineer", "Deep Learning Engineer"],
        req=["python", "pytorch", "tensorflow", "machine learning", "deep learning", "scikit-learn", "docker", "mlops", "sql"],
        nice=["kubernetes", "aws", "spark", "airflow", "nlp", "llms"],
        duties=["Train, evaluate and deploy deep learning models", "Build data and training pipelines that are reproducible", "Optimise inference latency and cost", "Set up model registry, monitoring and rollbacks", "Collaborate with research to move prototypes to production", "Write tooling that makes experiments repeatable"],
        mult=1.25),
    "ai_llm_engineer": dict(
        titles=["AI Engineer", "LLM Engineer", "Generative AI Engineer", "NLP Engineer"],
        req=["python", "llms", "nlp", "fastapi", "pytorch", "rest apis", "docker", "postgresql"],
        nice=["kubernetes", "aws", "redis", "mlops", "machine learning", "deep learning"],
        duties=["Build retrieval-augmented generation features end to end", "Design prompts, structured outputs and guardrails", "Evaluate model quality with offline test sets", "Control latency and cost of LLM-backed endpoints", "Integrate vector search with application data", "Handle failures, timeouts and fallbacks gracefully"],
        mult=1.3),
    "devops": dict(
        titles=["DevOps Engineer", "Site Reliability Engineer", "Cloud Engineer", "Platform Engineer"],
        req=["docker", "kubernetes", "aws", "terraform", "ci/cd", "linux", "bash", "git", "jenkins", "github actions"],
        nice=["prometheus", "grafana", "azure", "gcp", "python"],
        duties=["Automate infrastructure with code and review changes", "Build and maintain CI/CD pipelines", "Improve observability, alerting and incident response", "Reduce cloud cost without hurting reliability", "Harden clusters and manage secrets safely", "Support developers with tooling and runbooks"],
        mult=1.1),
    "data_engineer": dict(
        titles=["Data Engineer", "Analytics Engineer", "Big Data Engineer"],
        req=["python", "sql", "spark", "airflow", "etl", "kafka", "postgresql", "aws", "data modeling", "dbt"],
        nice=["docker", "kubernetes", "gcp", "scala", "terraform"],
        duties=["Build reliable batch and streaming data pipelines", "Model warehouse tables for analysts and data scientists", "Monitor data quality and fix upstream breakages", "Optimise slow queries and expensive jobs", "Own scheduling, backfills and lineage documentation", "Partner with teams to define data contracts"],
        mult=1.1),
    "android": dict(
        titles=["Android Developer", "Mobile Engineer - Android", "Kotlin Developer"],
        req=["kotlin", "android", "java", "rest apis", "git", "sql"],
        nice=["flutter", "graphql", "ci/cd", "react native"],
        duties=["Build and ship features in the Android app", "Improve startup time, battery use and crash rate", "Integrate APIs and handle offline states", "Write UI and unit tests for critical flows", "Work with designers on platform-native interactions", "Manage releases through the Play Console"],
        mult=0.95),
    "cross_platform": dict(
        titles=["Flutter Developer", "React Native Developer", "Mobile App Developer"],
        req=["flutter", "react native", "javascript", "typescript", "rest apis", "git"],
        nice=["android", "ios", "graphql", "figma", "ci/cd"],
        duties=["Ship one codebase to iOS and Android", "Integrate native modules where needed", "Keep animations smooth on low-end devices", "Automate builds and store releases", "Respond to crash reports and user feedback", "Collaborate on product design reviews"],
        mult=0.95),
    "qa": dict(
        titles=["QA Engineer", "SDET", "Test Automation Engineer"],
        req=["selenium", "pytest", "python", "java", "ci/cd", "agile", "sql", "git"],
        nice=["docker", "jenkins", "rest apis"],
        duties=["Design and maintain automated test suites", "Test APIs and UI flows before each release", "Triage failures and file clear defect reports", "Add checks to CI so regressions are caught early", "Grow coverage for critical user journeys", "Work with developers to improve testability"],
        mult=0.8),
}

LEVELS = {  # name: (min_years, max_years, base_min_lpa, base_spread_lpa, weight)
    "intern": (0, 0, 3.0, 3.0, 12),
    "junior": (0, 2, 6.0, 6.0, 38),
    "mid": (2, 5, 14.0, 10.0, 32),
    "senior": (5, 9, 28.0, 16.0, 18),
}
CITIES_IN = [("Bengaluru", 26), ("Hyderabad", 16), ("Pune", 14), ("Chennai", 9), ("Mumbai", 9),
             ("Gurugram", 7), ("Noida", 6), ("Delhi", 5), ("Kolkata", 4), ("Ahmedabad", 4)]
CITIES_ABROAD = [("Singapore", "Singapore"), ("Berlin", "Germany"), ("Dubai", "UAE"), ("Toronto", "Canada"), ("London", "UK")]
ADJ = ["Nimbus", "Orbit", "Lumen", "Quanta", "Vertex", "Tessera", "Harbor", "Cobalt", "Zephyr", "Aster", "Kite", "Bramble",
       "Meridian", "Sable", "Fathom", "Pylon", "Ember", "Juniper", "Atlas", "Mosaic"]
NOUN = ["Labs", "Systems", "Works", "Analytics", "Cloud", "Health", "Pay", "Logistics", "Mobility", "Learning", "Retail", "Robotics"]
INTROS = [
    "{company} is a growing team building {domain}. We are hiring a {title} to join our {team} group.",
    "At {company} we work on {domain}. This {title} role sits in the {team} team and ships to real users every week.",
    "{company} builds {domain}. As a {title} you will work closely with product, design and data colleagues.",
]
DOMAINS = ["payments infrastructure", "a learning platform for students", "supply-chain software", "a consumer health app",
           "tools for small businesses", "a marketplace for local services", "fleet and mobility software", "analytics for retailers"]
TEAMS = ["platform", "core product", "growth", "internal tools", "infrastructure", "customer experience"]


def pick_weighted(rng: random.Random, items: list[tuple]) -> tuple:
    total = sum(w for *_, w in items)
    r = rng.uniform(0, total)
    acc = 0.0
    for item in items:
        acc += item[-1]
        if r <= acc:
            return item
    return items[-1]


def make_job(rng: random.Random, idx: int) -> dict:
    fam_name = rng.choice(list(FAMILIES))
    fam = FAMILIES[fam_name]
    level = pick_weighted(rng, [(k, *v) for k, v in LEVELS.items()])[0]
    min_y, max_y, base_min, spread, _ = LEVELS[level]
    k_req = min(len(fam["req"]), rng.randint(4, 6))
    required = rng.sample(fam["req"], k_req)
    nice = rng.sample(fam["nice"], min(len(fam["nice"]), rng.randint(2, 3)))
    title = rng.choice(fam["titles"])
    title = {"intern": f"{title} Intern", "junior": title, "mid": title, "senior": f"Senior {title}"}[level]
    if level == "mid" and rng.random() < 0.3:
        title = f"{title} II"

    abroad = rng.random() < 0.08
    if abroad:
        city, country = rng.choice(CITIES_ABROAD)
        visa = rng.random() < 0.6
        mult = 2.2
    else:
        city = pick_weighted(rng, CITIES_IN)[0]
        country, visa, mult = "India", False, 1.0
    remote_type = rng.choices(["onsite", "hybrid", "remote"], weights=[45, 35, 20])[0]
    smin = round(base_min * fam["mult"] * mult * rng.uniform(0.9, 1.15), 1)
    smax = round(smin + spread * fam["mult"] * mult * rng.uniform(0.7, 1.2), 1)
    company = f"{rng.choice(ADJ)} {rng.choice(NOUN)}"

    duties = rng.sample(fam["duties"], 4)
    intro = rng.choice(INTROS).format(company=company, domain=rng.choice(DOMAINS), title=title, team=rng.choice(TEAMS))
    yrs = "No prior experience needed; projects and internships count." if level == "intern" else (
        f"You have {min_y:g}-{max_y:g} years of relevant experience.")
    desc = (
        f"{intro}\n\nWhat you will do:\n" + "\n".join(f"- {d}." for d in duties)
        + f"\n\nWhat we look for: {yrs} You are comfortable with {', '.join(required[:-1])} and {required[-1]}."
        + f" Nice to have: {', '.join(nice)}.\n\nWork mode: {remote_type}, based in {city}."
    )
    posted = REFERENCE_DATE - timedelta(days=rng.randint(0, 75))
    content_hash = hashlib.sha256(f"{title}|{company}|{desc}".encode()).hexdigest()
    return {
        "source_id": f"syn-{idx:04d}", "title": title, "company": company, "description": desc,
        "required_skills": required, "nice_skills": nice, "min_years": min_y, "max_years": max_y,
        "seniority": level, "city": city, "country": country, "remote_type": remote_type,
        "salary_min_lpa": smin, "salary_max_lpa": smax, "visa_sponsorship": visa,
        "posted_at": posted.isoformat(), "content_hash": content_hash,
        "meta": {"role_family": fam_name, "level": level, "synthetic": True},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/jobs.seed.jsonl")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    with out.open("w") as f:
        i = 0
        while i < args.n:
            job = make_job(rng, i + 1)
            if job["content_hash"] in seen:
                continue
            seen.add(job["content_hash"])
            f.write(json.dumps(job) + "\n")
            i += 1
    print(f"wrote {args.n} jobs to {out}")


if __name__ == "__main__":
    main()
