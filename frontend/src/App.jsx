import { useEffect, useRef, useState } from "react";
import { getHealth, postQuery } from "./api.js";

const EXAMPLES = [
  "What measures establish the Study in Hong Kong brand?",
  "Hostels in the City Scheme",
  "Top Talent Pass Scheme for technology start-ups",
  "What is the capital of France?",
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
      : health.embedding_provider === "openai"
        ? "OpenAI embeddings"
        : `${health.embedding_provider} embeddings`;
  const answering = health.llm_available
    ? health.llm_model || "language model"
    : "no language model";
  return `API online · ${embeddings} · ${answering}`;
}

function modeLabel(result) {
  if (result.refused || result.answer_mode === "refusal") {
    return "The retrieved paragraphs do not support an answer.";
  }
  if (result.answer_mode === "llm") return "Drafted from the cited paragraphs.";
  if (result.answer_mode === "extractive") {
    return "Quoted from the retrieved paragraphs, not summarised.";
  }
  return "From the retrieved paragraphs.";
}

function citedChunks(result) {
  if (!result || result.refused) return [];
  const chunks = Array.isArray(result.chunks) ? result.chunks : [];
  return chunks.filter((chunk) => chunk.supports_answer);
}

export default function App() {
  const [question, setQuestion] = useState("");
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

  async function ask(text) {
    const query = text.trim();
    if (!query) return;
    const id = ++request.current;
    setQuestion(query);
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const data = await postQuery(query);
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

  const cited = citedChunks(result);
  const citationOnly =
    result && !result.refused && cited.length === 0
      ? result.citations || []
      : [];

  return (
    <main className="page">
      <header className="mast">
        <p className="kicker">Chief Executive · 2026</p>
        <h1>Policy Address</h1>
        <p className="lede">
          Ask a question about the address. The answer stays inside the
          retrieved paragraphs, and each citation shows the official paragraph
          number with a short excerpt.
        </p>
        <p className={healthError ? "status bad" : "status"} role="status">
          {healthError || healthLine(health)}
        </p>
      </header>

      <form className="ask" onSubmit={onSubmit}>
        <label htmlFor="question">Question</label>
        <textarea
          id="question"
          name="question"
          rows={4}
          maxLength={2000}
          required
          value={question}
          placeholder="Ask about a measure in the 2026 Policy Address"
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={onKeyDown}
        />
        <div className="examples">
          <p id="examples-label">Examples</p>
          <div role="group" aria-labelledby="examples-label">
            {EXAMPLES.map((example) => (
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
          <button
            className="submit"
            type="submit"
            disabled={loading || !question.trim()}
          >
            {loading ? "Asking…" : "Ask"}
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
            <h2>Answer</h2>
            <p className="mode">{modeLabel(result)}</p>
            <div className={result.refused ? "answer refused" : "answer"}>
              {result.answer}
            </div>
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
