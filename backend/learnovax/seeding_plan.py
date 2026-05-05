"""
KB plan and relevance weighting for the Engagement Seeding Agent.

The directive specifies an exact KB shape (10 + 1 + 8 + 7 + 4 = 30 docs, plus
3 Mermaid diagrams and 4 TTS scripts). This module owns those constants so
they're tweakable in one place rather than scattered across the agent.

The relevance weighting table maps (doc_type, persona) -> relevance_score in
[0.0, 1.0]. These are reasonable defaults based on which persona normally
consumes which artifact — tune as you learn what your engineers actually
read most. The brief said "the weighting table we discussed" but didn't
ship one, so this is my proposal; treat it as the v1 default.
"""
from __future__ import annotations

from dataclasses import dataclass

# --------------------------------------------------------------------- doc plan

@dataclass(frozen=True)
class DocCategory:
    type: str                # becomes Document.type in the graph
    count: int               # how many docs of this type to generate
    source_hint: str         # "web" | "industry" | "web/tech-stack" | "synthesis"
    description: str         # used in the LLM prompt


KB_PLAN: tuple[DocCategory, ...] = (
    DocCategory(
        type="Feature Spec",
        count=10,
        source_hint="web",
        description="A specification of one product feature, derived from the company's "
                    "marketing/product pages. Should describe what the feature does, who "
                    "uses it, and the typical workflow.",
    ),
    DocCategory(
        type="Project Glossary",
        count=1,
        source_hint="synthesis",
        description="A single glossary defining the domain-specific terms and acronyms "
                    "an incoming engineer needs to know on day one.",
    ),
    DocCategory(
        type="Compliance Guide",
        count=8,
        source_hint="industry",
        description="A guide covering one industry standard or regulatory requirement "
                    "the engineering team must satisfy. For automotive verticals, "
                    "PRIORITIZE ISO 26262 and AUTOSAR. For medical, prioritize IEC 62304 "
                    "and ISO 13485. For fintech, prioritize PCI-DSS and SOC 2.",
    ),
    DocCategory(
        type="Runbook",
        count=7,
        source_hint="web/tech-stack",
        description="An operational runbook or API reference. Covers how to deploy, "
                    "monitor, debug, or call a key service in the company's stack. "
                    "Includes example commands and expected outputs.",
    ),
    DocCategory(
        type="Architecture Spec",
        count=4,
        source_hint="synthesis",
        description="A high-level architecture spec describing one subsystem or "
                    "service boundary. Should explain the components, the data flow, "
                    "and the key trade-offs.",
    ),
)


def total_doc_count() -> int:
    return sum(c.count for c in KB_PLAN)


assert total_doc_count() == 30, "KB plan must total exactly 30 docs per the directive"


# ------------------------------------------------------------ relevance weights

# (doc_type, persona) -> relevance_score in [0.0, 1.0]. A score of 0.0 means
# we don't write a RELEVANT_TO edge for that persona at all (saves edge spam).
# Architect cares broadly; Developer cares about features/runbooks/architecture;
# QA cares about features/compliance/runbooks. PO/BA/Scrum Master care about
# requirements, retrospectives, and business-facing feature specs. Tunable.
RELEVANCE_WEIGHTS: dict[tuple[str, str], float] = {
    # Feature Spec — everyone needs to know what they're building. POs and BAs
    # care most because it directly mirrors their requirements artifacts.
    ("Feature Spec",        "Architect"):    0.85,
    ("Feature Spec",        "Developer"):    0.95,
    ("Feature Spec",        "QA"):           0.90,
    ("Feature Spec",        "PO"):           0.95,
    ("Feature Spec",        "BA"):           0.95,
    ("Feature Spec",        "Scrum Master"): 0.55,
    # Project Glossary — universal onboarding asset.
    ("Project Glossary",    "Architect"):    0.80,
    ("Project Glossary",    "Developer"):    0.80,
    ("Project Glossary",    "QA"):           0.80,
    ("Project Glossary",    "PO"):           0.80,
    ("Project Glossary",    "BA"):           0.80,
    ("Project Glossary",    "Scrum Master"): 0.80,
    # Compliance Guide — QA owns conformance, Architect designs around it,
    # Developer needs working knowledge. PO/BA need to scope deliverables;
    # Scrum Master needs awareness for ceremony framing.
    ("Compliance Guide",    "Architect"):    0.90,
    ("Compliance Guide",    "Developer"):    0.65,
    ("Compliance Guide",    "QA"):           0.95,
    ("Compliance Guide",    "PO"):           0.70,
    ("Compliance Guide",    "BA"):           0.75,
    ("Compliance Guide",    "Scrum Master"): 0.40,
    # Runbook — Developer/QA daily-ops; Architect lighter touch.
    ("Runbook",             "Architect"):    0.55,
    ("Runbook",             "Developer"):    0.90,
    ("Runbook",             "QA"):           0.85,
    ("Runbook",             "PO"):           0.20,
    ("Runbook",             "BA"):           0.30,
    ("Runbook",             "Scrum Master"): 0.30,
    # Architecture Spec — Architect's bread-and-butter; Developer secondary;
    # QA reads to design integration tests.
    ("Architecture Spec",   "Architect"):    0.98,
    ("Architecture Spec",   "Developer"):    0.75,
    ("Architecture Spec",   "QA"):           0.55,
    ("Architecture Spec",   "PO"):           0.40,
    ("Architecture Spec",   "BA"):           0.45,
    ("Architecture Spec",   "Scrum Master"): 0.25,
    # Architecture Diagram — same audience as Architecture Spec, slightly
    # more accessible for QA + BA.
    ("Architecture Diagram","Architect"):    0.95,
    ("Architecture Diagram","Developer"):    0.80,
    ("Architecture Diagram","QA"):           0.65,
    ("Architecture Diagram","PO"):           0.60,
    ("Architecture Diagram","BA"):           0.65,
    ("Architecture Diagram","Scrum Master"): 0.40,
    # TTS Script — onboarding briefing for everyone, but lower weight because
    # they're supplements, not primary references.
    ("TTS Script",          "Architect"):    0.50,
    ("TTS Script",          "Developer"):    0.50,
    ("TTS Script",          "QA"):           0.50,
    ("TTS Script",          "PO"):           0.50,
    ("TTS Script",          "BA"):           0.50,
    ("TTS Script",          "Scrum Master"): 0.50,

    # ---------- New SDLC artifacts (Phase: SDLC Expansion) ----------
    # technical_asset — code/CI/CD artifacts. Heaviest for Dev, then Architect,
    # then QA (test pipelines).
    ("technical_asset",     "Architect"):    0.85,
    ("technical_asset",     "Developer"):    0.98,
    ("technical_asset",     "QA"):           0.75,
    ("technical_asset",     "PO"):           0.20,
    ("technical_asset",     "BA"):           0.25,
    ("technical_asset",     "Scrum Master"): 0.30,
    # PRD — PO/BA primary owners; Architect/Dev to understand intent.
    ("PRD",                 "Architect"):    0.80,
    ("PRD",                 "Developer"):    0.70,
    ("PRD",                 "QA"):           0.75,
    ("PRD",                 "PO"):           0.98,
    ("PRD",                 "BA"):           0.95,
    ("PRD",                 "Scrum Master"): 0.70,
    # Sprint Retrospective — Scrum Master primary; team-wide secondary.
    ("Sprint Retrospective","Architect"):    0.45,
    ("Sprint Retrospective","Developer"):    0.55,
    ("Sprint Retrospective","QA"):           0.55,
    ("Sprint Retrospective","PO"):           0.65,
    ("Sprint Retrospective","BA"):           0.55,
    ("Sprint Retrospective","Scrum Master"): 0.98,
}

PERSONAS: tuple[str, ...] = (
    "Architect",
    "Developer",
    "QA",
    "PO",            # Product Owner
    "BA",            # Business Analyst
    "Scrum Master",
)

# Engineering personas — used by the resume parser & skill-gap logic where
# we don't auto-route to PO/BA/Scrum Master because those don't typically
# come in via a resume scan.
ENGINEERING_PERSONAS: tuple[str, ...] = ("Architect", "Developer", "QA")


def relevance_for(doc_type: str, persona: str) -> float:
    return RELEVANCE_WEIGHTS.get((doc_type, persona), 0.0)


# Separate table for Task nodes since they're not Document nodes. The mapping
# is by issue type (Epic/Story/Bug). Epics matter most to PO/Architect; Stories
# matter most to Dev/QA/Scrum; Bugs matter most to Dev/QA. BAs care broadly.
TASK_RELEVANCE_WEIGHTS: dict[tuple[str, str], float] = {
    # Epic
    ("Epic",  "Architect"):    0.85,
    ("Epic",  "Developer"):    0.65,
    ("Epic",  "QA"):           0.55,
    ("Epic",  "PO"):           0.98,
    ("Epic",  "BA"):           0.90,
    ("Epic",  "Scrum Master"): 0.85,
    # Story
    ("Story", "Architect"):    0.55,
    ("Story", "Developer"):    0.95,
    ("Story", "QA"):           0.85,
    ("Story", "PO"):           0.85,
    ("Story", "BA"):           0.80,
    ("Story", "Scrum Master"): 0.90,
    # Bug
    ("Bug",   "Architect"):    0.55,
    ("Bug",   "Developer"):    0.95,
    ("Bug",   "QA"):           0.95,
    ("Bug",   "PO"):           0.55,
    ("Bug",   "BA"):           0.45,
    ("Bug",   "Scrum Master"): 0.65,
}


def task_relevance_for(issue_type: str, persona: str) -> float:
    return TASK_RELEVANCE_WEIGHTS.get((issue_type, persona), 0.0)


# --------------------------------------------------------- Mermaid + TTS plan

NUM_MERMAID_DIAGRAMS = 3
NUM_TTS_SCRIPTS = 4

# What each TTS script is for. Keeps the LLM prompt deterministic.
TTS_SCRIPT_PURPOSES: tuple[tuple[str, str], ...] = (
    ("Client Handoff - Executive Brief",
     "A 2-minute executive briefing on the engagement scope and vertical, suitable for "
     "a kickoff call with the client's leadership."),
    ("Client Handoff - Technical Brief",
     "A 3-minute technical briefing for the client's engineering leads, covering the "
     "tech stack and integration touchpoints."),
    ("SME Overview - Architecture",
     "A 3-minute briefing by an internal Architect SME explaining the product architecture "
     "and key design decisions to a new engineer."),
    ("SME Overview - Compliance",
     "A 2-minute briefing by an internal Compliance SME covering the must-know standards "
     "for this vertical and how they shape day-to-day engineering."),
)


# --------------------------------------------- vertical-specific compliance prio

COMPLIANCE_PRIORITY: dict[str, tuple[str, ...]] = {
    "automotive": ("ISO 26262", "AUTOSAR", "ASPICE", "MISRA C",
                   "ISO 21434", "UNECE WP.29", "AEC-Q100", "SOTIF (ISO 21448)"),
    "medical":    ("IEC 62304", "ISO 13485", "ISO 14971", "FDA 21 CFR Part 820",
                   "HIPAA", "GDPR (health data)", "IEC 60601", "MDR (EU 2017/745)"),
    "fintech":    ("PCI-DSS", "SOC 2", "ISO 27001", "PSD2",
                   "GDPR", "SOX", "FFIEC", "GLBA"),
    "industrial-iot": ("IEC 62443", "OPC-UA Security", "NIST SP 800-82", "ISO 27001",
                       "Modbus security", "NERC CIP", "IEC 61508", "ISA-95"),
    "general-saas":   ("SOC 2", "ISO 27001", "GDPR", "CCPA",
                       "OWASP Top 10", "NIST CSF", "HIPAA", "PCI-DSS (if payments)"),
}


def compliance_topics_for(vertical: str, n: int = 8) -> list[str]:
    """Return the top-N compliance topics for the given vertical."""
    topics = COMPLIANCE_PRIORITY.get(vertical, COMPLIANCE_PRIORITY["general-saas"])
    return list(topics[:n])


# =============================================================================
# SDLC Artifact Expansion (added in the SDLC enhancement phase)
# =============================================================================
#
# In addition to the 30 markdown docs + 3 diagrams + 4 TTS scripts, the
# Engagement Seeding Agent now also generates a full SDLC environment for
# the engagement: Jira tickets (Task nodes), technical_asset Documents
# (README, code snippet, CI/CD config), and PO/BA/Scrum artifacts (PRDs and
# retrospective templates). These constants keep counts and shapes in one
# place so they're easy to tune.

# ----- Jira tickets ----------------------------------------------------------

# Total tickets in [12, 15]. The mix is the *target* distribution; the agent
# enforces the lower bound and the totals.
JIRA_TICKET_TOTAL = 13   # within [12, 15]

# Issue type distribution. Sum must equal JIRA_TICKET_TOTAL.
JIRA_DISTRIBUTION = {
    "Epic":  3,
    "Story": 7,
    "Bug":   3,
}
assert sum(JIRA_DISTRIBUTION.values()) == JIRA_TICKET_TOTAL

JIRA_PRIORITIES: tuple[str, ...] = ("Highest", "High", "Medium", "Low")
JIRA_STATUSES: tuple[str, ...] = ("To Do", "In Progress", "In Review", "Done", "Blocked")

# Vertical-aware floor: at least N tickets must address the vertical's primary
# standards. The directive specifies 3 for automotive (AUTOSAR / ISO 26262).
VERTICAL_TICKET_FLOOR: dict[str, tuple[int, tuple[str, ...]]] = {
    "automotive":     (3, ("AUTOSAR", "ISO 26262")),
    "medical":        (3, ("IEC 62304", "ISO 13485")),
    "fintech":        (3, ("PCI-DSS", "SOC 2")),
    "industrial-iot": (3, ("IEC 62443",)),
    "general-saas":   (0, ()),
}


# ----- technical_asset -------------------------------------------------------
#
# Three concrete artifacts: a project-level README, one role-specific code
# snippet, and one CI/CD config. The "code snippet" is vertical-aware: C++ for
# automotive (AUTOSAR-flavored), Python elsewhere.

@dataclass(frozen=True)
class TechnicalAsset:
    label: str          # short identifier
    filename: str       # canonical filename (README.md, ci.yml, ...)
    description: str    # passed into the LLM prompt


def technical_assets_for(vertical: str) -> tuple[TechnicalAsset, ...]:
    """3 technical assets, with the code snippet flavored for the vertical."""
    if vertical == "automotive":
        snippet = TechnicalAsset(
            label="Code Snippet (C++ / AUTOSAR)",
            filename="ecu_diag_handler.cpp",
            description=(
                "A C++ code snippet illustrating an AUTOSAR-style diagnostic "
                "event handler with proper error code returns and MISRA C++ "
                "compliance hints in comments. ~50–80 lines, well-commented."
            ),
        )
        ci = TechnicalAsset(
            label="Jenkinsfile",
            filename="Jenkinsfile",
            description=(
                "A Jenkinsfile (declarative pipeline) for an automotive ECU "
                "build: stages for static analysis (cppcheck/Polyspace), unit "
                "tests, MISRA check, and an ISO 26262 work-product gate."
            ),
        )
    else:
        snippet = TechnicalAsset(
            label="Code Snippet (Python)",
            filename="example_service.py",
            description=(
                "A Python code snippet illustrating a representative service "
                "endpoint or data pipeline relevant to this engagement. "
                "~40–70 lines, type-hinted, with a short docstring."
            ),
        )
        ci = TechnicalAsset(
            label="GitHub Actions",
            filename=".github/workflows/ci.yml",
            description=(
                "A GitHub Actions workflow YAML covering: lint, unit tests, "
                "container build, and a deploy-on-tag job."
            ),
        )
    readme = TechnicalAsset(
        label="README",
        filename="README.md",
        description=(
            "A project-level README.md for the engagement repo. Sections: "
            "overview, architecture summary, local dev setup, running tests, "
            "deployment notes, contribution guidelines."
        ),
    )
    return (readme, snippet, ci)


# ----- PRDs and retrospectives -----------------------------------------------

NUM_PRDS = 2
NUM_SPRINT_RETROS = 2


# ----- Connection Vault (Config Page) ---------------------------------------
#
# A static manifest of external SDLC services this engagement *will* connect to
# in production. Phase 1 ships them all as SIMULATED so the frontend Config
# Page renders the integration list with placeholder credentials.

CONNECTION_VAULT_SERVICES: tuple[dict[str, str], ...] = (
    {
        "service":     "Jira",
        "category":    "ticketing",
        "base_url":    "https://example.atlassian.net",
        "scopes":      "read:issue, write:issue, read:project",
    },
    {
        "service":     "GitHub",
        "category":    "scm",
        "base_url":    "https://api.github.com",
        "scopes":      "repo, workflow, read:org",
    },
    {
        "service":     "Confluence",
        "category":    "documentation",
        "base_url":    "https://example.atlassian.net/wiki",
        "scopes":      "read:content, write:content",
    },
    {
        "service":     "Jenkins",
        "category":    "ci_cd",
        "base_url":    "https://jenkins.example.com",
        "scopes":      "Job.READ, Job.BUILD, Run.READ",
    },
)


def build_connection_vault() -> dict[str, dict]:
    """
    Returns the connection_vault JSON object that will populate the frontend
    Config Page. All services start SIMULATED with placeholder auth.
    """
    return {
        s["service"]: {
            "service":     s["service"],
            "category":    s["category"],
            "base_url":    s["base_url"],
            "scopes":      s["scopes"],
            "status":      "SIMULATED",
            "auth_type":   "Bearer/OAUTH Placeholder",
            "credentials": {
                "token":         "<PLACEHOLDER_TOKEN>",
                "refresh_token": "<PLACEHOLDER_REFRESH_TOKEN>",
                "client_id":     "<PLACEHOLDER_CLIENT_ID>",
                "client_secret": "<PLACEHOLDER_CLIENT_SECRET>",
            },
        }
        for s in CONNECTION_VAULT_SERVICES
    }
