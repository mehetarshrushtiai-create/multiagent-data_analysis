import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";

const API_URL = "http://localhost:8000";
const REPO_URL = "https://github.com/mehetarshrushtiai-create/data-analyst-agents";

const STATIONS = [
  { key: "profiler", label: "Profiler", name: "Read data", note: "Rows, types, gaps" },
  { key: "planner", label: "Planner", name: "Plan", note: "Question type and target" },
  { key: "cleaner", label: "Cleaner", name: "Clean", note: "Fix and fill values" },
  { key: "eda", label: "EDA", name: "Explore", note: "Charts and statistics" },
  { key: "modeler", label: "Modeler", name: "Model", note: "Four models compared" },
  { key: "critic", label: "Critic", name: "Review", note: "Checks for leakage" },
  { key: "reporter", label: "Reporter", name: "Report", note: "HTML and Markdown" },
];
const NAMES = Object.fromEntries(STATIONS.map((s) => [s.key, s.name]));

const METRIC_NAMES = {
  roc_auc: "ROC-AUC",
  accuracy: "Accuracy",
  f1_weighted: "F1 (weighted)",
  rmse: "RMSE",
  mae: "MAE",
  r2: "R²",
};

const EXAMPLES = [
  "What drives the outcome in this data?",
  "Which group has the highest average value?",
  "Summarize this dataset",
];

const asText = (v) => (typeof v === "string" ? v : JSON.stringify(v, null, 2));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const metricName = (k) => METRIC_NAMES[k] || k;
const chartAlt = (path) =>
  path.split("/").pop().replace(/\.png$/i, "").replace(/_/g, " ");

function formatBytes(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${Math.round(n / 1024)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

function stationStates(job, result) {
  const states = {};
  STATIONS.forEach((s) => (states[s.key] = { status: "idle", seconds: null }));
  if (!job) return { states, retries: 0 };

  const counts = {};
  job.steps.forEach((step) => {
    counts[step.node] = (counts[step.node] || 0) + 1;
    const before = states[step.node].seconds || 0;
    states[step.node] = {
      status: "done",
      seconds: Math.round((before + step.seconds) * 10) / 10,
    };
  });

  if (job.current) {
    const running = STATIONS.find((s) => job.current.label.startsWith(s.label));
    if (running) {
      states[running.key] = { status: "running", seconds: job.current.seconds };
    }
  }

  const planStep = job.steps.find((s) => s.node === "planner");
  const noModel = result
    ? result.needs_modeling === false
    : Boolean(planStep && planStep.detail.includes("no model needed"));
  if (noModel) {
    ["modeler", "critic"].forEach((k) => {
      if (states[k].status === "idle") states[k] = { status: "skipped", seconds: null };
    });
  }

  return { states, retries: Math.max(0, (counts.modeler || 0) - 1) };
}

function headlineScore(mr, task) {
  const tm = (mr && mr.test_metrics) || {};
  const order =
    task === "regression" ? ["rmse", "r2", "mae"] : ["roc_auc", "f1_weighted", "accuracy"];
  const key = order.find((k) => k in tm);
  return key ? { name: metricName(key), value: tm[key] } : null;
}

function Pipeline({ job, result }) {
  const { states, retries } = stationStates(job, result);
  return (
    <>
      <ol className="pipeline">
        {STATIONS.map((s) => {
          const st = states[s.key];
          let note = s.note;
          if (st.status === "running") note = `Working, ${st.seconds ?? 0}s`;
          if (st.status === "done") note = `Done in ${st.seconds}s`;
          if (st.status === "skipped") note = "Not needed here";
          return (
            <li key={s.key} className={`station ${st.status}`} title={`${s.label} agent`}>
              <span className="node" aria-hidden="true" />
              <span className="station-name">{s.name}</span>
              <span className="station-note">{note}</span>
            </li>
          );
        })}
      </ol>
      {retries > 0 && (
        <p className="notice">
          The reviewer found a suspected leak, so the model was re-run {retries}{" "}
          {retries === 1 ? "time" : "times"}.
        </p>
      )}
    </>
  );
}

function Results({ result, stamp }) {
  const mr = result.model_results;
  const hasModels = Boolean(mr);
  const hasCritic = Boolean(
    result.critic_report || (result.critic_findings || []).length > 0
  );
  const tabs = [
    { id: "summary", name: "Summary" },
    { id: "charts", name: "Charts" },
    ...(hasModels ? [{ id: "models", name: "Models" }] : []),
    ...(hasCritic ? [{ id: "review", name: "Review" }] : []),
    { id: "details", name: "Details" },
  ];

  const [tab, setTab] = useState("summary");
  const [zoom, setZoom] = useState(null);

  useEffect(() => {
    if (!zoom) return undefined;
    const onKey = (e) => e.key === "Escape" && setZoom(null);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [zoom]);

  function onTabKey(e, index) {
    let next = null;
    if (e.key === "ArrowRight") next = (index + 1) % tabs.length;
    if (e.key === "ArrowLeft") next = (index - 1 + tabs.length) % tabs.length;
    if (next === null) return;
    e.preventDefault();
    setTab(tabs[next].id);
    document.getElementById(`tab-${tabs[next].id}`)?.focus();
  }

  const src = (c) => `${API_URL}${c}?t=${stamp}`;
  const gallery = (list) =>
    list.length === 0 ? (
      <p className="muted">No charts were produced for this run.</p>
    ) : (
      <div className="gallery">
        {list.map((c) => (
          <button
            key={c}
            type="button"
            className="thumb"
            aria-label={`Enlarge chart: ${chartAlt(c)}`}
            onClick={() => setZoom({ src: src(c), alt: chartAlt(c) })}
          >
            <img src={src(c)} alt="" loading="lazy" />
          </button>
        ))}
      </div>
    );

  const modelOk = hasModels && !mr.error;
  const score = modelOk ? headlineScore(mr, result.task_type) : null;
  const isClassification = result.task_type === "classification";
  const maxImportance = modelOk
    ? Math.max(...(mr.top_features || []).map((f) => f.importance), 1e-9)
    : 1;

  return (
    <section className="results" aria-label="Results">
      <div className="results-head">
        <dl className="facts">
          <div>
            <dt>File</dt>
            <dd>{result.file_used}</dd>
          </div>
          <div>
            <dt>Question type</dt>
            <dd>{result.analysis_type}</dd>
          </div>
          {modelOk && (
            <>
              <div>
                <dt>Predicting</dt>
                <dd>{result.target_column}</dd>
              </div>
              <div>
                <dt>Best model</dt>
                <dd>{mr.best_model}</dd>
              </div>
            </>
          )}
          {score && (
            <div>
              <dt>{score.name} on unseen rows</dt>
              <dd>{score.value}</dd>
            </div>
          )}
        </dl>
        <div className="actions">
          <a className="btn primary" href={`${API_URL}${result.report_view_url}`} target="_blank" rel="noreferrer">
            Open report
          </a>
          <a className="btn" href={`${API_URL}${result.report_html_download}`}>
            Download HTML
          </a>
          <a className="btn" href={`${API_URL}${result.report_md_download}`}>
            Download Markdown
          </a>
        </div>
      </div>

      <div className="tabs" role="tablist" aria-label="Result sections">
        {tabs.map((t, i) => (
          <button
            key={t.id}
            id={`tab-${t.id}`}
            type="button"
            role="tab"
            aria-selected={tab === t.id}
            aria-controls={`panel-${t.id}`}
            tabIndex={tab === t.id ? 0 : -1}
            className={tab === t.id ? "tab selected" : "tab"}
            onClick={() => setTab(t.id)}
            onKeyDown={(e) => onTabKey(e, i)}
          >
            {t.name}
          </button>
        ))}
      </div>

      <div id={`panel-${tab}`} role="tabpanel" aria-labelledby={`tab-${tab}`} className="panel">
        {tab === "summary" && (
          <>
            <div className="prose lead-prose">
              <ReactMarkdown>{asText(result.report_summary)}</ReactMarkdown>
            </div>
            <h3>What the data shows</h3>
            <div className="prose">
              <ReactMarkdown>{asText(result.eda_insights)}</ReactMarkdown>
            </div>
          </>
        )}

        {tab === "charts" && gallery(result.charts)}

        {tab === "models" && hasModels && (
          <>
            {mr.error ? (
              <p className="notice error" role="alert">
                {mr.error}
              </p>
            ) : (
              <>
                <p className="prose-line">
                  Predicting <strong>{result.target_column}</strong> ({result.task_type}).{" "}
                  {result.target_reason}
                </p>
                <p className="muted">
                  Scored with {mr.cv_folds}-fold cross-validation on {metricName(mr.cv_metric)},
                  using training data only.
                  {result.task_type === "regression" ? " Lower is better." : ""}
                </p>

                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>Score</th>
                        <th>Spread</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(mr.results).map(([name, m]) => (
                        <tr key={name} className={name === mr.best_model ? "best" : ""}>
                          <td>
                            {name}
                            {name === mr.best_model && <span className="pill">Best</span>}
                          </td>
                          <td>
                            <span className="score-cell">
                              <span className="num">{m.cv_mean}</span>
                              {isClassification && (
                                <span className="bar" aria-hidden="true">
                                  <i style={{ width: `${Math.max(0, Math.min(1, m.cv_mean)) * 100}%` }} />
                                </span>
                              )}
                            </span>
                          </td>
                          <td className="num">{m.cv_std}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <h3>Tested once on {mr.n_test} unseen rows</h3>
                <dl className="facts compact">
                  {Object.entries(mr.test_metrics).map(([k, v]) => (
                    <div key={k}>
                      <dt>{metricName(k)}</dt>
                      <dd>{v}</dd>
                    </div>
                  ))}
                </dl>

                {mr.top_features && mr.top_features.length > 0 && (
                  <>
                    <h3>What drives the predictions</h3>
                    <ul className="importance">
                      {mr.top_features.map((f) => (
                        <li key={f.feature}>
                          <span className="imp-name">{f.feature}</span>
                          <span className="bar wide" aria-hidden="true">
                            <i style={{ width: `${(f.importance / maxImportance) * 100}%` }} />
                          </span>
                          <span className="num">{f.importance}</span>
                        </li>
                      ))}
                    </ul>
                    <p className="muted">
                      SHAP shows what the model relies on. It does not show what causes the
                      outcome.
                    </p>
                  </>
                )}

                {result.explain_charts.length > 0 && gallery(result.explain_charts)}

                <p className="muted">
                  Features used: {mr.features.join(", ")}.{" "}
                  {Object.keys(mr.dropped).length > 0 &&
                    `Not used: ${Object.entries(mr.dropped)
                      .map(([c, why]) => `${c} (${why})`)
                      .join(", ")}.`}
                </p>
                {mr.model_file && <p className="muted">Saved model: {mr.model_file}</p>}
                {mr.explain_error && (
                  <p className="notice error">Some charts failed: {mr.explain_error}</p>
                )}
                {mr.tracking_error && (
                  <p className="notice error">MLflow logging failed: {mr.tracking_error}</p>
                )}
              </>
            )}
          </>
        )}

        {tab === "review" && hasCritic && (
          <>
            {result.excluded_features && result.excluded_features.length > 0 && (
              <p className="notice">
                The reviewer removed suspected leakage features and re-ran the model:{" "}
                <strong>{result.excluded_features.join(", ")}</strong> (attempts:{" "}
                {result.critic_retries + 1}). Check that these really are leaks and not
                legitimately strong predictors.
              </p>
            )}
            <ul className="findings">
              {result.critic_findings.map((f, i) => (
                <li key={i} className={f.severity}>
                  <span className="sev">
                    {f.severity === "info" ? "Note" : f.severity === "error" ? "Error" : "Warning"}
                  </span>
                  <span>
                    {f.detail}
                    <span className="check"> {f.check.replace(/_/g, " ")}</span>
                  </span>
                </li>
              ))}
            </ul>
            <div className="prose">
              <ReactMarkdown>{asText(result.critic_report)}</ReactMarkdown>
            </div>
          </>
        )}

        {tab === "details" && (
          <>
            <h3>Plan</h3>
            <div className="prose">
              <ReactMarkdown>{asText(result.plan)}</ReactMarkdown>
            </div>
            <h3>Data summary</h3>
            <pre className="code">{result.data_summary}</pre>
            <h3>Cleaning log</h3>
            <pre className="code">{result.cleaning_log}</pre>
            <h3>Statistics from exploration</h3>
            <pre className="code">{result.eda_stats}</pre>
            <details>
              <summary>Code written by the agents</summary>
              <h3>Cleaning code</h3>
              <pre className="code">{result.cleaning_code}</pre>
              <h3>Exploration code</h3>
              <pre className="code">{result.eda_code}</pre>
            </details>
          </>
        )}
      </div>

      {zoom && (
        <div
          className="lightbox"
          role="dialog"
          aria-modal="true"
          aria-label="Chart preview"
          onClick={() => setZoom(null)}
        >
          <img src={zoom.src} alt={zoom.alt} />
          <button type="button" className="btn" onClick={() => setZoom(null)}>
            Close
          </button>
        </div>
      )}
    </section>
  );
}

export default function App() {
  const [file, setFile] = useState(null);
  const [question, setQuestion] = useState("");
  const [result, setResult] = useState(null);
  const [job, setJob] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [stamp, setStamp] = useState(0);
  const [dragging, setDragging] = useState(false);
  const bandRef = useRef(null);
  const resultsRef = useRef(null);

  const scrollTo = (ref) => {
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    ref.current?.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
  };

  useEffect(() => {
    if (result) scrollTo(resultsRef);
  }, [result]);

  function pickFile(f) {
    if (!f) return;
    if (!/\.(csv|zip)$/i.test(f.name)) {
      setError("Choose a .csv or .zip file.");
      return;
    }
    setError("");
    setFile(f);
  }

  async function analyze() {
    if (!file || question.trim().length < 3 || loading) return;
    setLoading(true);
    setError("");
    setResult(null);
    setJob(null);
    scrollTo(bandRef);

    const form = new FormData();
    form.append("file", file);
    form.append("question", question);

    try {
      const start = await fetch(`${API_URL}/jobs`, { method: "POST", body: form });
      if (!start.ok) {
        const data = await start.json().catch(() => ({}));
        throw new Error(data.detail || `Server error ${start.status}`);
      }
      const { job_id } = await start.json();

      let failures = 0;
      while (true) {
        await sleep(1000);
        let res;
        try {
          res = await fetch(`${API_URL}/jobs/${job_id}`);
        } catch (e) {
          failures += 1;
          if (failures >= 5) throw new Error("Lost connection to the server.");
          continue;
        }
        if (res.status === 404) {
          throw new Error(
            "The server restarted and lost this job. This happens when a code file is saved while an analysis runs. Run it again."
          );
        }
        if (!res.ok) throw new Error(`Server error ${res.status}`);
        failures = 0;

        const data = await res.json();
        setJob(data);

        if (data.status === "done") {
          setResult(data.result);
          setStamp(Date.now()); // avoids showing cached old charts
          break;
        }
        if (data.status === "error") {
          throw new Error(data.error || "Analysis failed.");
        }
      }
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  let status = "";
  if (job && job.status === "queued") status = "Waiting for another analysis to finish.";
  else if (job && job.current) status = `Working on: ${job.current.label}`;
  else if (job && job.status === "done") status = `Finished in ${job.total_seconds} seconds.`;

  const canSubmit = Boolean(file) && question.trim().length >= 3 && !loading;

  return (
    <>
      <header className="site-header">
        <div className="wrap header-row">
          <span className="wordmark">
            <svg width="26" height="26" viewBox="0 0 26 26" aria-hidden="true">
              <path d="M5 18 L13 7 L21 18" fill="none" stroke="currentColor" strokeWidth="2" />
              <circle cx="5" cy="18" r="3.2" fill="currentColor" />
              <circle cx="13" cy="7" r="3.2" fill="currentColor" />
              <circle cx="21" cy="18" r="3.2" fill="currentColor" />
            </svg>
            Multi-Agent Data Analyst
          </span>
          <a className="header-link" href={REPO_URL} target="_blank" rel="noreferrer">
            Source on GitHub
          </a>
        </div>
      </header>

      <main>
        <section className="hero">
          <div className="wrap hero-grid">
            <div>
              <h1>Ask your data a question</h1>
              <p className="lead">
                Upload a CSV and ask in plain English. Seven agents clean the data, explore it,
                compare models, check their own work and write you a report.
              </p>
            </div>

            <form
              className="composer"
              onSubmit={(e) => {
                e.preventDefault();
                analyze();
              }}
            >
              <label
                className={`dropzone${dragging ? " dragging" : ""}${file ? " has-file" : ""}`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragging(false);
                  pickFile(e.dataTransfer.files && e.dataTransfer.files[0]);
                }}
              >
                <input
                  type="file"
                  accept=".csv,.zip"
                  onChange={(e) => pickFile(e.target.files && e.target.files[0])}
                />
                {file ? (
                  <span>
                    <strong>{file.name}</strong>
                    <span className="muted"> {formatBytes(file.size)}. Click to choose another file.</span>
                  </span>
                ) : (
                  <span>
                    <strong>Choose a CSV</strong> or drop it here.
                    <span className="muted"> A ZIP with a CSV inside also works.</span>
                  </span>
                )}
              </label>

              <label className="field">
                <span>Your question</span>
                <textarea
                  rows={3}
                  placeholder="For example: which passengers were most likely to survive?"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                />
              </label>

              <div className="chips">
                {EXAMPLES.map((q) => (
                  <button key={q} type="button" className="chip" onClick={() => setQuestion(q)}>
                    {q}
                  </button>
                ))}
              </div>

              <button type="submit" className="btn primary wide" disabled={!canSubmit}>
                {loading ? "Analyzing..." : "Analyze data"}
              </button>

              {error && (
                <p className="notice error" role="alert">
                  {error}
                </p>
              )}

              <p className="fine-print">
                A few sample rows and summary statistics are sent to the Gemini API to write the
                analysis code. The full file stays on this machine.
              </p>
            </form>
          </div>
        </section>

        <section className="band" ref={bandRef} aria-label="Analysis progress">
          <div className="wrap">
            <Pipeline job={job} result={result} />
            {job && job.status === "queued" && (
              <p className="band-line">Waiting for another analysis to finish.</p>
            )}
            {job && job.steps.length > 0 && (
              <ul className="log">
                {job.steps.map((s, i) => {
                  const attempt = s.label.match(/\(attempt \d+\)/);
                  return (
                    <li key={i}>
                      <strong>
                        {NAMES[s.node]}
                        {attempt ? ` ${attempt[0]}` : ""}
                      </strong>{" "}
                      {s.detail}
                    </li>
                  );
                })}
              </ul>
            )}
            {job && job.status === "done" && job.total_seconds != null && (
              <p className="band-line">Finished in {job.total_seconds}s.</p>
            )}
            <p className="sr-only" aria-live="polite">
              {status}
            </p>
          </div>
        </section>

        {result && (
          <div className="wrap" ref={resultsRef}>
            <Results result={result} stamp={stamp} />
          </div>
        )}
      </main>

      <footer className="site-footer">
        <div className="wrap">
          Built by Shrushti Mehetar. Reports are generated automatically, so check the code in the
          Details tab before relying on a result.
        </div>
      </footer>
    </>
  );
}