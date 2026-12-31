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
  "API unreachable. From the repository root, run: uvicorn backend.main:app --reload";

function excerpt(text, limit = 320) {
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
  if (!health) return "Checking the API…";
  const embeddings =
    health.embedding_provider === "local"
      ? "offline embeddings"
      : `${health.embedding_provider} embeddings`;
  let answering = "offline guidance";
  if (health.llm_available) {
    const providerLabel =
      health.llm_provider === "hkbu"
        ? "HKBU API"
        : health.llm_provider || "API";
    answering = `${providerLabel} (${health.llm_model || "language model"})`;
  }
  return `API online · ${embeddings} · ${answering}`;
}

function modeLabel(result) {
  if (result.refused || result.answer_mode === "refusal") {
    return "The retrieved paragraphs do not support an answer.";
  }
  if (result.answer_mode === "llm") {
    return result.llm_provider === "hkbu"
      ? `Drafted via HKBU REST API (${result.llm_model || "model"}) from the cited paragraphs.`
      : "Drafted from the cited paragraphs.";
  }
  if (result.answer_mode === "extractive") {
    return "Offline mode: quoted from the retrieved paragraphs (no language model configured).";
  }
  return "From the retrieved paragraphs.";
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

function ChecklistSection({ title, items, muted = false }) {
  if (!Array.isArray(items) || items.length === 0) return null;
  return (
    <div className={muted ? "checklist-card muted" : "checklist-card"}>
      <h3>{title}</h3>
      <ul>
        {items.map((item, idx) => (
          <li key={`${title}-${idx}`}>{item}</li>
        ))}
      </ul>
    </div>
  );
}

export default function App() {
  const [question, setQuestion] = useState("");
  const [k, setK] = useState(4);
  const [personas, setPersonas] = useState(FALLBACK_PERSONAS);
  const [selectedPersona, setSelectedPersona] = useState("student");
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const request = useRef(0);
  const resultRef = useRef(null);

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
    try {
      const data = await postQuery(query, k, personaOverride || null);
      if (id !== request.current) return;
      setResult(data);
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
  const citationOnly =
    result && !result.refused && cited.length === 0
      ? result.citations || []
      : [];

  return (
    <main className="page">
      <header className="mast">
        <p className="kicker">Chief Executive · 2026 · Action Guide</p>
        <h1>Policy Address</h1>
        <p className="lede">
          Pick your role to turn Chapter III (E) policy measures into a cited
          action checklist—what applies to you, what is changing, timelines,
          next steps, and what the Policy Address leaves unspecified.
        </p>
        <p className={healthError ? "status bad" : "status"} role="status">
          {healthError || healthLine(health)}
        </p>
      </header>

      <section className="persona-section" aria-label="Select your role">
        <p className="section-label">I am asking as</p>
        <div className="persona-grid" role="group" aria-label="User role">
          {personas.map((persona) => {
            const active = selectedPersona === persona.id;
            return (
              <button
                key={persona.id}
                type="button"
                className={active ? "persona-card active" : "persona-card"}
                aria-pressed={active}
                disabled={loading}
                onClick={() => setSelectedPersona(persona.id)}
              >
                <span className="persona-title">{persona.short_label}</span>
                <span className="persona-sub">{persona.label}</span>
              </button>
            );
          })}
          <button
            type="button"
            className={!selectedPersona ? "persona-card active" : "persona-card"}
            aria-pressed={!selectedPersona}
            disabled={loading}
            onClick={() => setSelectedPersona("")}
          >
            <span className="persona-title">General</span>
            <span className="persona-sub">Plain paragraph Q&amp;A</span>
          </button>
        </div>
        {activePersona ? (
          <p className="persona-desc">
            {activePersona.description} Focus paragraphs:{" "}
            {activePersona.focus_paragraphs.join(", ")}.
          </p>
        ) : null}
      </section>

      <form className="ask" onSubmit={onSubmit}>
        <label htmlFor="question">Question</label>
        <textarea
          id="question"
          name="question"
          rows={3}
          maxLength={2000}
          required
          value={question}
          placeholder={
            activePersona
              ? `Ask as a ${activePersona.label.toLowerCase()}…`
              : "Ask about a measure in the 2026 Policy Address"
          }
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={onKeyDown}
        />
        <div className="examples">
          <p id="examples-label">
            {activePersona
              ? `Suggested questions for ${activePersona.short_label}`
              : "Examples"}
          </p>
          <div role="group" aria-labelledby="examples-label">
            {examples.map((example) => (
              <button
                key={example}
                type="button"
                disabled={loading}
                onClick={() => ask(example)}
              >
                {example}
              </button>
            ))}
          </div>
        </div>
        <div className="ask-row">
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
          <button
            className="submit"
            type="submit"
            disabled={loading || !question.trim()}
          >
            {loading ? "Checking…" : "Get guidance"}
          </button>
        </div>
      </form>

      <section
        className="result"
        ref={resultRef}
        aria-live="polite"
        aria-busy={loading}
      >
        {error ? (
          <p className="error" role="alert">
            {error}
          </p>
        ) : null}
        {loading ? <p className="pending">Looking up paragraphs…</p> : null}
        {result ? (
          <>
            {checklist ? (
              <div className="checklist">
                <h2>Action checklist · {checklist.persona_label}</h2>
                <p className="mode">{modeLabel(result)}</p>
                <div className="checklist-grid">
                  <ChecklistSection
                    title="What applies to you"
                    items={checklist.applies_to_you}
                  />
                  <ChecklistSection
                    title="What's changing"
                    items={checklist.whats_changing}
                  />
                  <ChecklistSection
                    title="Timeline"
                    items={checklist.timeline}
                  />
                  <ChecklistSection
                    title="Next steps"
                    items={checklist.next_steps}
                  />
                </div>
                <ChecklistSection
                  title="What the Policy Address doesn't specify yet"
                  items={checklist.not_specified}
                  muted
                />
              </div>
            ) : null}

            <h2>{checklist ? "Supporting answer" : "Answer"}</h2>
            {!checklist ? <p className="mode">{modeLabel(result)}</p> : null}
            <div className={result.refused ? "answer refused" : "answer"}>
              {result.answer}
            </div>
            {verification && !result.refused ? (
              <p
                className={
                  verification.all_citations_valid && verification.has_citations
                    ? "verify ok"
                    : "verify warn"
                }
              >
                {verification.all_citations_valid && verification.has_citations
                  ? `Citations verified: paragraph${verification.cited_paragraphs.length === 1 ? "" : "s"} ${verification.cited_paragraphs.join(", ")}`
                  : !verification.has_citations
                    ? "No paragraph citations found in answer text."
                    : `Unverified citations: ${verification.invalid_citations.join(", ")}`}
              </p>
            ) : null}
            <h2>
              {cited.length
                ? `Cited paragraphs (${cited.length})`
                : "Cited paragraphs"}
            </h2>
            {cited.length > 0 ? (
              <ul className="citations">
                {cited.map((chunk) => {
                  const where = contextLine(chunk);
                  return (
                    <li key={chunk.paragraph} className="citation">
                      <p className="number" aria-hidden="true">
                        {chunk.paragraph}
                      </p>
                      <div>
                        <h3>{chunk.citation}</h3>
                        {where ? <p className="where">{where}</p> : null}
                        <p className="excerpt">{excerpt(chunk.text)}</p>
                      </div>
                    </li>
                  );
                })}
              </ul>
            ) : citationOnly.length > 0 ? (
              <ul className="citations">
                {citationOnly.map((citation) => (
                  <li key={citation} className="citation">
                    <h3>{citation}</h3>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="none">No paragraphs were cited.</p>
            )}
            {others.length > 0 ? (
              <details className="other-retrieved">
                <summary>
                  Other retrieved paragraphs ({others.length}) — not used as
                  support
                </summary>
                <ul className="citations muted-list">
                  {others.map((chunk) => {
                    const where = contextLine(chunk);
                    return (
                      <li key={chunk.paragraph} className="citation muted">
                        <p className="number" aria-hidden="true">
                          {chunk.paragraph}
                        </p>
                        <div>
                          <h3>{chunk.citation}</h3>
                          {where ? <p className="where">{where}</p> : null}
                          <p className="excerpt">{excerpt(chunk.text)}</p>
                          <p className="scores">
                            cosine {chunk.cosine.toFixed(3)} · keyword overlap{" "}
                            {chunk.keyword_overlap.toFixed(2)}
                          </p>
                        </div>
                      </li>
                    );
                  })}
                </ul>
              </details>
            ) : null}
          </>
        ) : !loading && !error ? (
          <p className="none">
            An unsupported question is refused instead of answered from
            outside the address.
          </p>
        ) : null}
      </section>

      <footer>
        <p>
          {health?.corpus ||
            "Chief Executive's 2026 Policy Address, paragraphs 1–449"}
        </p>
      </footer>
    </main>
  );
}
