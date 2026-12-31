import { useEffect, useRef, useState } from "react";
import { getHealth, getPersonas, postQuery } from "./api.js";

const DEFAULT_EXAMPLES = [
  "What measures establish the Study in Hong Kong brand?",
  "Hostels in the City Scheme",
  "Top Talent Pass Scheme for technology start-ups",
  "What is the capital of France?",
];

const FALLBACK_PERSONAS = [
  {
    id: "student",
    label: "Incoming non-local student",
    short_label: "Student",
    description:
      "Study in Hong Kong promotion, recruitment activities, student hostels, hostel standards, DSS schools, and short-term training visas.",
    focus_paragraphs: [145, 146, 147, 148, 149, 150, 152],
    example_questions: [
      "What measures establish the Study in Hong Kong brand and recruitment activities?",
      "What standards will the Code of Practice for Operating Student Hostels set for non-local students?",
      "What new visa category will allow non-locals to participate in short-term training programmes in Hong Kong?",
    ],
  },
  {
    id: "gba_grad",
    label: "GBA campus graduate",
    short_label: "GBA graduate",
    description:
      "Graduates from Greater Bay Area campuses of Hong Kong universities using the extended IANG pilot arrangement.",
    focus_paragraphs: [147],
    example_questions: [
      "Will the pilot for graduates from GBA campuses of Hong Kong universities under the Immigration Arrangements for Non-local Graduates be extended?",
      "How can graduates from GBA campuses stay or work in Hong Kong under the 2026 Policy Address?",
    ],
  },
  {
    id: "startup_ttps",
    label: "Tech start-up founder / TTPS",
    short_label: "TTPS / Founder",
    description:
      "Top Talent Pass Scheme extension-of-stay exemptions for technology start-ups, AI additions to the Talent List, and invited-person visas.",
    focus_paragraphs: [152],
    example_questions: [
      "What proof is relaxed for technology start-up proprietors applying for an extension of stay under the Top Talent Pass Scheme?",
      "How many professions does the Talent List cover, and will categories relating to AI application be added?",
      "How will the Immigration Facilitation Scheme for Invited Persons expand beyond the Member States of the ASEAN?",
    ],
  },
  {
    id: "operator",
    label: "School / hostel operator",
    short_label: "School / Hostel",
    description:
      "Hostels in the City Scheme conversions, student hostel land sales, the hostel Code of Practice, DSS Expansion, and international school sites.",
    focus_paragraphs: [148, 149, 150, 151],
    example_questions: [
      "How many bed spaces has the Hostels in the City Scheme secured, and when will the first student hostel site be put up for sale?",
      "What standards will the Code of Practice for Operating Student Hostels set for non-local students?",
      "How many Direct Subsidy Scheme schools have been allowed to admit non-local students, and when does their intake of new overseas students begin?",
      "Where does the Government plan to allocate sites for the development of international schools?",
    ],
  },
];

const UNREACHABLE =
  "API offline — run: uvicorn backend.main:app --reload";

function RoleIcon({ id }) {
  const common = {
    width: 22,
    height: 22,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.8,
    strokeLinecap: "round",
    strokeLinejoin: "round",
    "aria-hidden": true,
  };
  if (id === "student") {
    return (
      <svg {...common}>
        <path d="M22 10 12 5 2 10l10 5 10-5Z" />
        <path d="M6 12v5c0 1.5 2.7 3 6 3s6-1.5 6-3v-5" />
      </svg>
    );
  }
  if (id === "gba_grad") {
    return (
      <svg {...common}>
        <circle cx="12" cy="12" r="9" />
        <path d="M3 12h18" />
        <path d="M12 3a15 15 0 0 1 4 9 15 15 0 0 1-4 9 15 15 0 0 1-4-9 15 15 0 0 1 4-9Z" />
      </svg>
    );
  }
  if (id === "startup_ttps") {
    return (
      <svg {...common}>
        <path d="M4.5 16.5c-1.5 1.26-2 5-2 5s3.74-.5 5-2c.71-.84.7-2.13-.09-2.91a2.18 2.18 0 0 0-2.91-.09Z" />
        <path d="m12 15-3-3a22 22 0 0 1 2-3.95A12.88 12.88 0 0 1 22 2c0 2.72-.78 7.5-6 11a22.35 22.35 0 0 1-4 2Z" />
        <path d="M9 12H4s.55-3.03 2-4c1.62-1.08 5 0 5 0" />
        <path d="M12 15v5s3.03-.55 4-2c1.08-1.62 0-5 0-5" />
      </svg>
    );
  }
  return (
    <svg {...common}>
      <path d="M3 21h18" />
      <path d="M5 21V7l7-4 7 4v14" />
      <path d="M9 11h1" />
      <path d="M14 11h1" />
      <path d="M9 15h1" />
      <path d="M14 15h1" />
    </svg>
  );
}

function excerpt(text, limit = 260) {
  const clean = String(text || "").replace(/\s+/g, " ").trim();
  if (clean.length <= limit) return clean;
  const slice = clean.slice(0, limit);
  const space = slice.lastIndexOf(" ");
  const cut = space > limit * 0.6 ? slice.slice(0, space) : slice;
  return `${cut.trimEnd()}…`;
}

function contextLine(chunk) {
  const specific = [chunk.section, chunk.heading].filter(Boolean);
  if (specific.length) return specific.join(" · ");
  return chunk.chapter || "";
}

function healthLine(health) {
  if (!health) return "Checking API…";
  const embeddings =
    health.embedding_provider === "local"
      ? "Local FAISS"
      : `${health.embedding_provider} embeddings`;
  let answering = "Offline mode";
  if (health.llm_available) {
    const providerLabel =
      health.llm_provider === "hkbu"
        ? "HKBU API"
        : health.llm_provider || "API";
    answering = `${providerLabel} · ${health.llm_model || "LLM"}`;
  }
  return `${answering} · ${embeddings}`;
}

function modeLabel(result) {
  if (result.refused || result.answer_mode === "refusal") {
    return "No supporting passage found — refusing to guess.";
  }
  if (result.answer_mode === "llm") {
    return result.llm_provider === "hkbu"
      ? `Generated via HKBU REST API (${result.llm_model || "model"}) strictly from cited paragraphs.`
      : "Generated strictly from the cited paragraphs.";
  }
  return "Offline mode: extracted directly from the retrieved paragraphs.";
}

function citedChunks(result) {
  if (!result || result.refused) return [];
  const chunks = Array.isArray(result.chunks) ? result.chunks : [];
  return chunks.filter((chunk) => chunk.supports_answer);
}

function otherChunks(result) {
  if (!result) return [];
  const chunks = Array.isArray(result.chunks) ? result.chunks : [];
  if (result.refused) return chunks;
  return chunks.filter((chunk) => !chunk.supports_answer);
}

function checklistToMarkdown(checklist, query) {
  const sections = [
    ["What applies to you", checklist.applies_to_you],
    ["What's changing", checklist.whats_changing],
    ["Timeline", checklist.timeline],
    ["Next steps", checklist.next_steps],
    ["What the Policy Address doesn't specify yet", checklist.not_specified],
  ];
  const lines = [
    `# Action Checklist: ${checklist.persona_label}`,
    `Question: ${query}`,
    "",
  ];
  for (const [title, items] of sections) {
    if (!items?.length) continue;
    lines.push(`## ${title}`);
    for (const item of items) {
      const prefix = title === "Next steps" ? "- [ ] " : "- ";
      lines.push(`${prefix}${item}`);
    }
    lines.push("");
  }
  return lines.join("\n").trim();
}

function ChecklistCard({ title, items, variant = "default" }) {
  if (!Array.isArray(items) || items.length === 0) return null;
  return (
    <div className={`card checklist-card ${variant}`}>
      <h3>{title}</h3>
      <ul className="plain-list">
        {items.map((item, idx) => (
          <li key={`${title}-${idx}`}>{item}</li>
        ))}
      </ul>
    </div>
  );
}

export default function App() {
  const [step, setStep] = useState("choose_role");
  const [question, setQuestion] = useState("");
  const [k, setK] = useState(4);
  const [personas, setPersonas] = useState(FALLBACK_PERSONAS);
  const [selectedPersona, setSelectedPersona] = useState("");
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [checkedSteps, setCheckedSteps] = useState({});
  const [expandedChunks, setExpandedChunks] = useState({});
  const [copied, setCopied] = useState(false);

  const request = useRef(0);
  const resultRef = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => {
    let cancelled = false;
    let timer = 0;

    async function check() {
      try {
        const data = await getHealth();
        if (cancelled) return;
        setHealth(data);
        setHealthError("");
        try {
          const loaded = await getPersonas();
          if (!cancelled && loaded.length > 0) setPersonas(loaded);
        } catch {
          // Keep fallback persona definitions if /personas is unavailable.
        }
      } catch {
        if (cancelled) return;
        setHealth(null);
        setHealthError(UNREACHABLE);
        timer = window.setTimeout(check, 3000);
      }
    }

    check();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, []);

  function chooseRole(personaId) {
    setSelectedPersona(personaId);
    setStep("ask");
    setError("");
    window.setTimeout(() => inputRef.current?.focus(), 50);
  }

  function backToRoles() {
    setStep("choose_role");
  }

  function reveal() {
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    window.requestAnimationFrame(() => {
      resultRef.current?.scrollIntoView({
        behavior: reduce ? "auto" : "smooth",
        block: "nearest",
      });
    });
  }

  async function ask(text, personaOverride = selectedPersona) {
    const query = text.trim();
    if (!query) return;
    const id = ++request.current;
    setQuestion(query);
    setLoading(true);
    setError("");
    setResult(null);
    setCheckedSteps({});
    setExpandedChunks({});
    setCopied(false);
    try {
      const data = await postQuery(query, k, personaOverride || null);
      if (id !== request.current) return;
      setResult(data);
      setHistory((prev) => {
        const next = [
          {
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            query: data.query || query,
            persona: personaOverride || "",
            result: data,
          },
          ...prev.filter(
            (item) =>
              !(
                item.query === (data.query || query) &&
                item.persona === (personaOverride || "")
              ),
          ),
        ];
        return next.slice(0, 6);
      });
    } catch (err) {
      if (id !== request.current) return;
      setError(err instanceof Error ? err.message : "The query failed.");
    } finally {
      if (id === request.current) {
        setLoading(false);
        reveal();
      }
    }
  }

  function restoreHistory(entry) {
    setSelectedPersona(entry.persona);
    setQuestion(entry.query);
    setResult(entry.result);
    setError("");
    setCheckedSteps({});
    setExpandedChunks({});
    setCopied(false);
    reveal();
  }

  function toggleStep(idx) {
    setCheckedSteps((prev) => ({ ...prev, [idx]: !prev[idx] }));
  }

  function toggleChunk(paragraph) {
    setExpandedChunks((prev) => ({ ...prev, [paragraph]: !prev[paragraph] }));
  }

  async function copyChecklist() {
    if (!result?.action_checklist) return;
    try {
      await navigator.clipboard.writeText(
        checklistToMarkdown(result.action_checklist, result.query || question),
      );
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopied(false);
    }
  }

  function onSubmit(event) {
    event.preventDefault();
    ask(question);
  }

  function onKeyDown(event) {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
      event.preventDefault();
      ask(question);
    }
  }

  const activePersona = personas.find((p) => p.id === selectedPersona) || null;
  const examples = activePersona
    ? activePersona.example_questions
    : DEFAULT_EXAMPLES;
  const cited = citedChunks(result);
  const others = otherChunks(result);
  const verification = result?.citation_verification;
  const checklist = result && !result.refused ? result.action_checklist : null;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <span className="brand-dot" aria-hidden="true" />
            <span className="brand-title">2026 Policy Address Guide</span>
            <span className="brand-tag">Chapter III (E)</span>
          </div>
          <div
            className={healthError ? "status-pill bad" : health ? "status-pill ok" : "status-pill"}
            role="status"
          >
            <span className="status-indicator" aria-hidden="true" />
            <span>{healthError || healthLine(health)}</span>
          </div>
        </div>
      </header>

      <main className="container">
        {step === "choose_role" ? (
          <section className="hero" aria-label="Choose your role">
            <div className="stepper">
              <span className="step-badge active">1. Who are you?</span>
              <span className="step-sep" aria-hidden="true">→</span>
              <span className="step-badge">2. Ask &amp; get action steps</span>
            </div>

            <h1>Turn Hong Kong&apos;s 2026 Policy Address into clear next steps.</h1>
            <p className="hero-sub">
              Pick the role that best matches you. Every answer is grounded in
              official paragraphs, verified for citations, and flags what the
              policy document does not specify yet.
            </p>

            <div className="role-grid">
              {personas.map((persona) => (
                <button
                  key={persona.id}
                  type="button"
                  className="role-card"
                  onClick={() => chooseRole(persona.id)}
                >
                  <div className="role-icon">
                    <RoleIcon id={persona.id} />
                  </div>
                  <div className="role-body">
                    <h2>{persona.label}</h2>
                    <p>{persona.description}</p>
                    <div className="role-meta">
                      <span className="pill">
                        Paragraphs {persona.focus_paragraphs.join(", ")}
                      </span>
                      <span className="role-cta">Select →</span>
                    </div>
                  </div>
                </button>
              ))}
            </div>

            <div className="general-row">
              <button
                type="button"
                className="btn-secondary"
                onClick={() => chooseRole("")}
              >
                Or continue with General Q&amp;A (all paragraphs 1–449) →
              </button>
            </div>
          </section>
        ) : (
          <div className="workspace">
            <div className="workspace-bar">
              <button
                type="button"
                className="btn-ghost"
                onClick={backToRoles}
              >
                ← Change role
              </button>
              <div className="active-role">
                {activePersona ? (
                  <>
                    <RoleIcon id={activePersona.id} />
                    <span>{activePersona.label}</span>
                  </>
                ) : (
                  <span>General Q&amp;A</span>
                )}
              </div>
              <div className="stepper compact">
                <span className="step-badge done">1. Role</span>
                <span className="step-sep" aria-hidden="true">→</span>
                <span className="step-badge active">2. Guidance</span>
              </div>
            </div>

            <form className="card ask-card" onSubmit={onSubmit}>
              <label className="field-label" htmlFor="question">
                {activePersona
                  ? `What do you need help with as a ${activePersona.label.toLowerCase()}?`
                  : "Ask a question about the 2026 Policy Address"}
              </label>
              <div className="input-row">
                <textarea
                  ref={inputRef}
                  id="question"
                  name="question"
                  rows={2}
                  maxLength={2000}
                  required
                  value={question}
                  placeholder="Type your question, or click one of the suggestions below…"
                  onChange={(event) => setQuestion(event.target.value)}
                  onKeyDown={onKeyDown}
                />
              </div>

              <div className="ask-footer">
                <div className="ask-controls">
                  <label className="k-control" htmlFor="top-k">
                    Retrieve
                    <select
                      id="top-k"
                      value={k}
                      disabled={loading}
                      onChange={(event) => setK(Number(event.target.value))}
                    >
                      <option value={4}>Top 4</option>
                      <option value={6}>Top 6</option>
                      <option value={8}>Top 8</option>
                    </select>
                  </label>
                  <span className="hint">PII is redacted before sending</span>
                </div>
                <button
                  className="btn-primary"
                  type="submit"
                  disabled={loading || !question.trim()}
                >
                  {loading
                    ? "Analyzing…"
                    : activePersona
                      ? "Get action checklist"
                      : "Ask"}
                </button>
              </div>

              <div className="chips-section">
                <span className="chips-label">Suggested questions</span>
                <div className="chips">
                  {examples.map((example) => (
                    <button
                      key={example}
                      type="button"
                      className="chip"
                      disabled={loading}
                      onClick={() => ask(example)}
                    >
                      {example}
                    </button>
                  ))}
                </div>
              </div>
            </form>

            {history.length > 0 ? (
              <div className="history-bar" aria-label="Recent questions">
                <span className="history-label">Recent</span>
                <div className="history-list">
                  {history.map((entry) => (
                    <button
                      key={entry.id}
                      type="button"
                      className={
                        result === entry.result ? "history-chip active" : "history-chip"
                      }
                      onClick={() => restoreHistory(entry)}
                    >
                      {entry.query.length > 48
                        ? `${entry.query.slice(0, 48)}…`
                        : entry.query}
                    </button>
                  ))}
                </div>
              </div>
            ) : null}

            <section
              className="results"
              ref={resultRef}
              aria-live="polite"
              aria-busy={loading}
            >
              {error ? (
                <div className="banner error" role="alert">
                  {error}
                </div>
              ) : null}

              {loading ? (
                <div className="card loading-card">
                  <span className="spinner" aria-hidden="true" />
                  <span>
                    Searching official paragraphs and verifying citations…
                  </span>
                </div>
              ) : null}

              {result ? (
                <div className="result-stack">
                  <div className="trust-bar">
                    <span className="mode-text">{modeLabel(result)}</span>
                    <div className="trust-pills">
                      {result.pii_redacted ? (
                        <span className="badge info">
                          PII redacted ({result.redaction_types.join(", ")})
                        </span>
                      ) : null}
                      {verification && !result.refused ? (
                        <span
                          className={
                            verification.all_citations_valid &&
                            verification.has_citations
                              ? "badge ok"
                              : "badge warn"
                          }
                        >
                          {verification.all_citations_valid &&
                          verification.has_citations
                            ? `Citations verified: P${verification.cited_paragraphs.join(", P")}`
                            : !verification.has_citations
                              ? "No citations found"
                              : `Unverified: P${verification.invalid_citations.join(", P")}`}
                        </span>
                      ) : null}
                    </div>
                  </div>

                  {checklist ? (
                    <div className="checklist-panel">
                      <div className="panel-header">
                        <div>
                          <h2>Action Checklist</h2>
                          <p className="panel-sub">
                            Tailored for {checklist.persona_label}
                          </p>
                        </div>
                        <button
                          type="button"
                          className="btn-secondary small"
                          onClick={copyChecklist}
                        >
                          {copied ? "Copied ✓" : "Copy checklist"}
                        </button>
                      </div>

                      <div className="checklist-grid">
                        <ChecklistCard
                          title="What applies to you"
                          items={checklist.applies_to_you}
                        />
                        <ChecklistCard
                          title="What's changing"
                          items={checklist.whats_changing}
                        />
                        <ChecklistCard
                          title="Timeline"
                          items={checklist.timeline}
                        />
                        <div className="card checklist-card next-steps">
                          <h3>Next steps</h3>
                          <ul className="check-list">
                            {checklist.next_steps.map((item, idx) => {
                              const done = !!checkedSteps[idx];
                              return (
                                <li key={`step-${idx}`}>
                                  <label className={done ? "check-item done" : "check-item"}>
                                    <input
                                      type="checkbox"
                                      checked={done}
                                      onChange={() => toggleStep(idx)}
                                    />
                                    <span>{item}</span>
                                  </label>
                                </li>
                              );
                            })}
                          </ul>
                        </div>
                      </div>

                      <ChecklistCard
                        title="What the Policy Address doesn't specify yet"
                        items={checklist.not_specified}
                        variant="amber"
                      />
                    </div>
                  ) : null}

                  <div className={result.refused ? "card answer-card refused" : "card answer-card"}>
                    <div className="panel-header tight">
                      <h2>{checklist ? "Direct summary" : "Answer"}</h2>
                    </div>
                    <p className="answer-text">{result.answer}</p>
                  </div>

                  <div className="sources-panel">
                    <h2>
                      Cited paragraphs
                      {cited.length > 0 ? ` (${cited.length})` : ""}
                    </h2>
                    {cited.length > 0 ? (
                      <div className="source-list">
                        {cited.map((chunk) => {
                          const isExpanded = !!expandedChunks[chunk.paragraph];
                          const where = contextLine(chunk);
                          return (
                            <article key={chunk.paragraph} className="card source-card">
                              <div className="source-head">
                                <span className="para-badge">
                                  Paragraph {chunk.paragraph}
                                </span>
                                <span className="source-scores">
                                  overlap {chunk.keyword_overlap.toFixed(2)}
                                </span>
                              </div>
                              {where ? <p className="source-where">{where}</p> : null}
                              <p className="source-text">
                                {isExpanded ? chunk.text : excerpt(chunk.text)}
                              </p>
                              {chunk.text.length > 260 ? (
                                <button
                                  type="button"
                                  className="link-btn"
                                  onClick={() => toggleChunk(chunk.paragraph)}
                                >
                                  {isExpanded ? "Show less" : "Read full paragraph"}
                                </button>
                              ) : null}
                            </article>
                          );
                        })}
                      </div>
                    ) : (
                      <p className="empty-state">No paragraphs were cited.</p>
                    )}

                    {others.length > 0 ? (
                      <details className="other-drawer">
                        <summary>
                          Other retrieved paragraphs ({others.length}) — not used as support
                        </summary>
                        <div className="source-list muted">
                          {others.map((chunk) => {
                            const where = contextLine(chunk);
                            return (
                              <article key={chunk.paragraph} className="card source-card muted">
                                <div className="source-head">
                                  <span className="para-badge muted">
                                    Paragraph {chunk.paragraph}
                                  </span>
                                  <span className="source-scores">
                                    cosine {chunk.cosine.toFixed(3)} · overlap{" "}
                                    {chunk.keyword_overlap.toFixed(2)}
                                  </span>
                                </div>
                                {where ? <p className="source-where">{where}</p> : null}
                                <p className="source-text">{excerpt(chunk.text)}</p>
                              </article>
                            );
                          })}
                        </div>
                      </details>
                    ) : null}
                  </div>
                </div>
              ) : !loading && !error ? (
                <div className="card empty-card">
                  <p>
                    Select a suggested question above or type your own. If the
                    2026 Policy Address does not cover your question, the system
                    refuses rather than guessing.
                  </p>
                </div>
              ) : null}
            </section>
          </div>
        )}
      </main>

      <footer className="footer">
        <p>
          Source: Chief Executive&apos;s 2026 Policy Address (paragraphs 1–449) ·
          HKBU CST Final Year Project
        </p>
      </footer>
    </div>
  );
}
