import { useState, useEffect } from "react";
import axios from "axios";
import "./App.css";
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer,
  PieChart, Pie, Cell, LineChart, Line, CartesianGrid,
} from "recharts";

const API = "http://localhost:8000";

const DEPARTMENTS = [
  "sales", "accounting", "hr", "technical", "support",
  "management", "IT", "product_mng", "marketing", "RandD",
];

const initial = {
  satisfaction_level: 0.5,
  last_evaluation: 0.7,
  number_project: 3,
  average_monthly_hours: 200,
  time_spend_company: 3,
  work_accident: 0,
  promotion_last_5years: 0,
  department: "sales",
  salary: "medium",
};

const NAV_ITEMS = [
  {
    id: "predict", label: "Predict",
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
        <path d="M3 12h4l3-8 4 16 3-8h4" />
      </svg>
    ),
  },
  {
    id: "batch", label: "Batch CSV",
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
        <path d="M4 4h16v16H4z" /><path d="M8 8h8M8 12h8M8 16h5" />
      </svg>
    ),
  },
  {
    id: "dashboard", label: "Analytics",
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
        <path d="M4 20V10M10 20V4M16 20v-7M22 20H2" />
      </svg>
    ),
  },
  {
    id: "history", label: "History",
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
        <circle cx="12" cy="12" r="9" /><path d="M12 7v5l3 2" />
      </svg>
    ),
  },
  {
    id: "model", label: "Model Card",
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
        <path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z" /><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5" />
      </svg>
    ),
  },
];

export default function App() {
  const [view, setView] = useState("predict");
  const [form, setForm] = useState(initial);
  const [result, setResult] = useState(null);
  const [drivers, setDrivers] = useState([]);
  const [history, setHistory] = useState([]);
  const [modelInfo, setModelInfo] = useState(null);
  const [analytics, setAnalytics] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [batchResult, setBatchResult] = useState(null);
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchError, setBatchError] = useState("");

  const update = (e) => {
    const { name, value, type } = e.target;
    setForm((f) => ({ ...f, [name]: type === "number" ? Number(value) : value }));
  };

  const submit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);
    setDrivers([]);
    try {
      let data;
      try {
        const res = await axios.post(`${API}/predict/explain`, form);
        data = res.data;
      } catch {
        const res = await axios.post(`${API}/predict`, form);
        data = res.data;
      }
      setResult(data);
      if (Array.isArray(data.top_drivers)) setDrivers(data.top_drivers);
    } catch {
      setError("Prediction failed. Ensure the FastAPI server is running on :8000.");
    } finally {
      setLoading(false);
    }
  };

  const handleBatch = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBatchLoading(true);
    setBatchError("");
    setBatchResult(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await axios.post(`${API}/predict/batch`, fd, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      if (res.data.error) setBatchError(res.data.error);
      else setBatchResult(res.data);
    } catch {
      setBatchError("Batch upload failed. Ensure the backend is running on :8000.");
    } finally {
      setBatchLoading(false);
    }
  };

  const downloadBatchCsv = () => {
    if (!batchResult?.csv) return;
    const blob = new Blob([batchResult.csv], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "hr_attrition_predictions.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  useEffect(() => {
    if (view === "history") {
      axios.get(`${API}/history`).then((r) => setHistory(Array.isArray(r.data) ? r.data : [])).catch(() => setHistory([]));
    }
    if (view === "model") {
      axios.get(`${API}/model-info`).then((r) => setModelInfo(r.data)).catch(() => setModelInfo(null));
    }
    if (view === "dashboard") {
      axios.get(`${API}/analytics`).then((r) => setAnalytics(r.data)).catch(() => setAnalytics(null));
    }
  }, [view]);

  const prob = result ? Math.round(result.probability * 100) : 0;
  const ringColor =
    result?.risk_label === "High" ? "#f43f5e" : result?.risk_label === "Medium" ? "#f59e0b" : "#10b981";
  const circumference = 2 * Math.PI * 52;
  const strokeDash = circumference - (prob / 100) * circumference;

  return (
    <div className="app">
      {/* ===== Top Glass Navigation Bar ===== */}
      <header className="navbar">
        <div className="navbar-inner">
          <div className="brand">
            <div className="brand-mark">HR</div>
            <div className="brand-copy">
              <strong>Employee Exit Predictor</strong>
              <span>Attrition Intelligence Platform</span>
            </div>
          </div>

          <nav className="nav-pills" aria-label="Primary navigation">
            {NAV_ITEMS.map((item) => (
              <button
                key={item.id}
                className={`nav-pill ${view === item.id ? "active" : ""}`}
                onClick={() => setView(item.id)}
              >
                <span className="nav-icon">{item.icon}</span>
                <span>{item.label}</span>
              </button>
            ))}
          </nav>

          <div className="nav-meta">
            <div className="meta-chip">
              <span>AUC</span>
              <strong>0.992</strong>
            </div>
            <div className="live-chip">
              <i />
              Live
            </div>
          </div>
        </div>
      </header>

      {/* ===== Workspace ===== */}
      <main className="workspace">
        {view !== "predict" && (
          <div className="view-banner">
            <div>
              <div className="kicker">Workforce Intelligence Engine</div>
              <h1 className="view-title">
                {NAV_ITEMS.find((n) => n.id === view)?.label}
              </h1>
            </div>
          </div>
        )}

        {/* ===== PREDICT ===== */}
        {view === "predict" && (
          <div className="predict-layout">
            <section className="glass-card">
              <div className="card-head">
                <h2>Employee Feature Console</h2>
                <span>9 INPUTS</span>
              </div>
              <form onSubmit={submit} className="form-grid">
                <div className="field">
                  <label>Satisfaction Level (0–1)</label>
                  <input name="satisfaction_level" type="number" step="0.01" min="0" max="1" value={form.satisfaction_level} onChange={update} />
                </div>
                <div className="field">
                  <label>Last Evaluation (0–1)</label>
                  <input name="last_evaluation" type="number" step="0.01" min="0" max="1" value={form.last_evaluation} onChange={update} />
                </div>
                <div className="field">
                  <label>Number of Projects</label>
                  <input name="number_project" type="number" min="1" max="20" value={form.number_project} onChange={update} />
                </div>
                <div className="field">
                  <label>Avg Monthly Hours</label>
                  <input name="average_monthly_hours" type="number" min="50" max="400" value={form.average_monthly_hours} onChange={update} />
                </div>
                <div className="field">
                  <label>Tenure (Years)</label>
                  <input name="time_spend_company" type="number" min="1" max="20" value={form.time_spend_company} onChange={update} />
                </div>
                <div className="field">
                  <label>Department</label>
                  <select name="department" value={form.department} onChange={update}>
                    {DEPARTMENTS.map((d) => <option key={d}>{d}</option>)}
                  </select>
                </div>
                <div className="field">
                  <label>Salary Band</label>
                  <select name="salary" value={form.salary} onChange={update}>
                    <option value="low">low</option>
                    <option value="medium">medium</option>
                    <option value="high">high</option>
                  </select>
                </div>
                <div className="field field-toggle">
                  <label htmlFor="wa">Work Accident</label>
                  <input id="wa" type="checkbox" checked={form.work_accident === 1}
                         onChange={(e) => setForm((f) => ({ ...f, work_accident: e.target.checked ? 1 : 0 }))} />
                </div>
                <div className="field field-toggle">
                  <label htmlFor="pr">Promoted (5 Yrs)</label>
                  <input id="pr" type="checkbox" checked={form.promotion_last_5years === 1}
                         onChange={(e) => setForm((f) => ({ ...f, promotion_last_5years: e.target.checked ? 1 : 0 }))} />
                </div>
                <button type="submit" className="primary-btn" disabled={loading}>
                  {loading ? "Running Inference…" : "Run Attrition Analysis →"}
                </button>
              </form>
              {error && <div className="error-box">{error}</div>}
            </section>

            <section className="glass-card telemetry-card">
              <div className="card-head">
                <h2>Risk Telemetry</h2>
                <span>{result ? "LIVE INFERENCE" : "STANDBY"}</span>
              </div>

              {!result ? (
                <div className="telemetry-empty">
                  <div className="radar-ring">READY</div>
                  <p>Configure employee attributes on the left and run inference to view exit probability, risk band, and SHAP drivers.</p>
                </div>
              ) : (
                <>
                  <div className="gauge-wrap">
                    <div className="gauge-circle">
                      <svg width="128" height="128" viewBox="0 0 128 128">
                        <circle cx="64" cy="64" r="52" fill="none" stroke="rgba(148,163,184,0.14)" strokeWidth="10" />
                        <circle
                          cx="64" cy="64" r="52" fill="none"
                          stroke={ringColor} strokeWidth="10" strokeLinecap="round"
                          strokeDasharray={circumference}
                          strokeDashoffset={strokeDash}
                          style={{ transition: "stroke-dashoffset 0.6s ease" }}
                        />
                      </svg>
                      <div className="gauge-value">
                        <strong>{prob}%</strong>
                        <span>Exit Prob</span>
                      </div>
                    </div>
                    <div className="verdict-box">
                      <span className={`risk-chip ${result.risk_label.toLowerCase()}`}>
                        {result.risk_label} Risk
                      </span>
                      <h3>{result.will_leave ? "Likely to Leave" : "Likely to Stay"}</h3>
                      <p>Predicted using tuned Random Forest ensemble (500 trees).</p>
                    </div>
                  </div>

                  {drivers.length > 0 && (
                    <div className="shap-section">
                      <h4>SHAP Local Attribution (Top Drivers)</h4>
                      {drivers.map((d) => {
                        const pct = Math.min(Math.abs(d.impact) * 180, 100);
                        return (
                          <div key={d.feature} className="driver-row">
                            <span className="driver-name">
                              {d.feature.replace("num__", "").replace("cat__", "")}
                            </span>
                            <div className="driver-bar-wrap">
                              <div
                                className={`driver-bar ${d.impact >= 0 ? "pos" : "neg"}`}
                                style={{ width: `${pct}%` }}
                              />
                            </div>
                            <span className="driver-val">
                              {d.impact >= 0 ? "+" : ""}{d.impact.toFixed(3)}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </>
              )}
            </section>
          </div>
        )}

        {/* ===== BATCH ===== */}
        {view === "batch" && (
          <section className="glass-card">
            <div className="card-head">
              <h2>Batch CSV Scoring</h2>
              <span>BULK INFERENCE</span>
            </div>
            <p className="page-desc" style={{ marginBottom: 18 }}>
              Upload a CSV containing: satisfaction_level, last_evaluation, number_project, average_monthly_hours, time_spend_company, work_accident, promotion_last_5years, department, salary.
            </p>
            <div className="upload-zone">
              <input type="file" accept=".csv" onChange={handleBatch} disabled={batchLoading} />
              {batchLoading && <p className="page-desc">Scoring batch…</p>}
            </div>
            {batchError && <div className="error-box">{batchError}</div>}
            {batchResult && (
              <>
                <div className="kpi-bento">
                  <div className="kpi-card"><span>Rows Scored</span><strong>{batchResult.rows}</strong></div>
                  <div className="kpi-card"><span>High Risk</span><strong style={{ color: "#fb7185" }}>{batchResult.high_risk}</strong></div>
                  <div className="kpi-card"><span>Medium Risk</span><strong style={{ color: "#fbbf24" }}>{batchResult.medium_risk}</strong></div>
                </div>
                <div className="kpi-bento" style={{ gridTemplateColumns: "1fr 1fr" }}>
                  <div className="kpi-card"><span>Low Risk</span><strong style={{ color: "#34d399" }}>{batchResult.low_risk}</strong></div>
                  <button type="button" className="primary-btn" onClick={downloadBatchCsv}>
                    Download Scored CSV ↓
                  </button>
                </div>
              </>
            )}
          </section>
        )}

        {/* ===== DASHBOARD ===== */}
        {view === "dashboard" && (
          <section>
            {!analytics || analytics.total === 0 ? (
              <div className="glass-card">
                <p className="page-desc">No predictions recorded yet. Run single or batch predictions first.</p>
              </div>
            ) : (
              <>
                <div className="kpi-bento">
                  <div className="kpi-card"><span>Total Scored</span><strong>{analytics.total}</strong></div>
                  <div className="kpi-card"><span>Avg Exit Probability</span><strong>{(analytics.avg_probability * 100).toFixed(1)}%</strong></div>
                  <div className="kpi-card"><span>High-Risk Flagged</span><strong style={{ color: "#fb7185" }}>{analytics.risk_distribution.find((r) => r.name === "High")?.value ?? 0}</strong></div>
                </div>

                <div className="chart-bento">
                  <div className="chart-box">
                    <h3>Risk Band Distribution</h3>
                    <ResponsiveContainer width="100%" height={250}>
                      <PieChart>
                        <Pie data={analytics.risk_distribution} dataKey="value" nameKey="name" outerRadius={88} label>
                          {analytics.risk_distribution.map((_, i) => {
                            const colors = ["#10b981", "#f59e0b", "#f43f5e"];
                            return <Cell key={i} fill={colors[i % 3]} />;
                          })}
                        </Pie>
                        <Tooltip contentStyle={{ background: "#0b101c", border: "1px solid rgba(148,163,184,0.2)", borderRadius: 10 }} />
                      </PieChart>
                    </ResponsiveContainer>
                  </div>

                  <div className="chart-box">
                    <h3>Volume by Department</h3>
                    <ResponsiveContainer width="100%" height={250}>
                      <BarChart data={analytics.by_department}>
                        <CartesianGrid stroke="rgba(148,163,184,0.08)" vertical={false} />
                        <XAxis dataKey="department" tick={{ fontSize: 11, fill: "#7c8ca3" }} />
                        <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: "#7c8ca3" }} />
                        <Tooltip contentStyle={{ background: "#0b101c", border: "1px solid rgba(148,163,184,0.2)", borderRadius: 10 }} />
                        <Bar dataKey="count" fill="#38bdf8" radius={[6, 6, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="chart-box">
                  <h3>Exit Probability Telemetry (Last 20)</h3>
                  <ResponsiveContainer width="100%" height={230}>
                    <LineChart data={analytics.trend}>
                      <CartesianGrid stroke="rgba(148,163,184,0.08)" vertical={false} />
                      <XAxis dataKey="time" tick={{ fontSize: 11, fill: "#7c8ca3" }} />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: "#7c8ca3" }} />
                      <Tooltip contentStyle={{ background: "#0b101c", border: "1px solid rgba(148,163,184,0.2)", borderRadius: 10 }} />
                      <Line type="monotone" dataKey="probability" stroke="#818cf8" strokeWidth={2.5} dot={{ r: 3 }} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </>
            )}
          </section>
        )}

        {/* ===== HISTORY ===== */}
        {view === "history" && (
          <section className="glass-card">
            <div className="card-head">
              <h2>Prediction Ledger</h2>
              <span>SQLITE STORE</span>
            </div>
            {history.length === 0 ? (
              <p className="page-desc">No predictions saved yet.</p>
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Timestamp</th><th>Sat.</th><th>Hours</th><th>Tenure</th>
                      <th>Dept</th><th>Salary</th><th>Prob</th><th>Risk</th>
                    </tr>
                  </thead>
                  <tbody>
                    {history.map((h) => (
                      <tr key={h.id}>
                        <td>{h.created_at?.slice(0, 19).replace("T", " ")}</td>
                        <td>{h.satisfaction_level}</td>
                        <td>{h.average_monthly_hours}</td>
                        <td>{h.time_spend_company}</td>
                        <td>{h.department}</td>
                        <td>{h.salary}</td>
                        <td>{(h.probability * 100).toFixed(1)}%</td>
                        <td>{h.risk_label}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        )}

        {/* ===== MODEL CARD ===== */}
        {view === "model" && (
          <section>
            {!modelInfo ? (
              <div className="glass-card"><p className="page-desc">/model-info endpoint unavailable.</p></div>
            ) : (
              <>
                <div className="mc-header">
                  <div>
                    <div className="mc-badge">Production Artifact</div>
                    <h2 className="mc-title">{modelInfo.model}</h2>
                    <p className="mc-subtitle">{modelInfo.algorithm}</p>
                  </div>
                  <div className="mc-auc">
                    <span>Test ROC-AUC</span>
                    <strong>{modelInfo.metrics.test_roc_auc}</strong>
                  </div>
                </div>

                <div className="mc-metrics">
                  {[
                    { label: "CV ROC-AUC", value: modelInfo.metrics.cv_roc_auc },
                    { label: "Precision", value: modelInfo.metrics.precision_left },
                    { label: "Recall", value: modelInfo.metrics.recall_left },
                    { label: "F1 Score", value: modelInfo.metrics.f1_left },
                    { label: "Accuracy", value: modelInfo.metrics.accuracy },
                  ].map((m) => (
                    <div key={m.label} className="mc-metric">
                      <span>{m.label}</span>
                      <strong>{m.value}</strong>
                    </div>
                  ))}
                </div>

                <div className="mc-panel">
                  <h3 className="mc-panel-title">Feature Importance Ranking</h3>
                  <ResponsiveContainer width="100%" height={420}>
                    <BarChart
                      data={modelInfo.feature_importance}
                      layout="vertical"
                      margin={{ top: 8, right: 30, bottom: 8, left: 10 }}
                      barCategoryGap="18%"
                    >
                      <CartesianGrid stroke="rgba(148,163,184,0.08)" horizontal={false} />
                      <XAxis type="number" domain={[0, "dataMax"]} tick={{ fontSize: 11, fill: "#7c8ca3" }} />
                      <YAxis
                        type="category"
                        dataKey="feature"
                        width={170}
                        interval={0}
                        tick={{ fontSize: 11, fill: "#e2e8f0" }}
                        tickFormatter={(v) =>
                          v.replace("num__", "").replace("cat__", "").replace("department_", "dept_")
                        }
                      />
                      <Tooltip
                        cursor={{ fill: "rgba(56,189,248,0.12)" }}
                        contentStyle={{ background: "#0b101c", border: "1px solid rgba(148,163,184,0.2)", borderRadius: 10 }}
                        formatter={(value) => [value, "Importance"]}
                      />
                      <Bar dataKey="importance" fill="url(#barGrad)" radius={[0, 6, 6, 0]} activeBar={{ fill: "#818cf8" }}>
                        <defs>
                          <linearGradient id="barGrad" x1="0" y1="0" x2="1" y2="0">
                            <stop offset="0%" stopColor="#38bdf8" />
                            <stop offset="100%" stopColor="#818cf8" />
                          </linearGradient>
                        </defs>
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>

                <div className="mc-panel">
                  <h3 className="mc-panel-title">Confusion Matrix (Test Set)</h3>
                  <div className="cm-grid">
                    <div className="cm-col-head"></div>
                    <div className="cm-col-head">Pred Stay (0)</div>
                    <div className="cm-col-head">Pred Leave (1)</div>

                    <div className="cm-row-head">Actual Stay (0)</div>
                    <div className="cm-cell cm-tn">
                      <strong>{modelInfo.confusion_matrix.true_stay_pred_stay}</strong>
                      <span>True Negative</span>
                    </div>
                    <div className="cm-cell cm-fp">
                      <strong>{modelInfo.confusion_matrix.true_stay_pred_leave}</strong>
                      <span>False Positive</span>
                    </div>

                    <div className="cm-row-head">Actual Leave (1)</div>
                    <div className="cm-cell cm-fn">
                      <strong>{modelInfo.confusion_matrix.true_leave_pred_stay}</strong>
                      <span>False Negative</span>
                    </div>
                    <div className="cm-cell cm-tp">
                      <strong>{modelInfo.confusion_matrix.true_leave_pred_leave}</strong>
                      <span>True Positive</span>
                    </div>
                  </div>
                  <p className="mc-note">
                    Only <strong>29</strong> leavers missed out of <strong>714</strong>; only <strong>5</strong> false alarms out of <strong>2,286</strong> stayers.
                  </p>
                </div>

                <div className="mc-panel">
                  <h3 className="mc-panel-title">Training Data & Governance</h3>
                  <ul className="mc-list">
                    <li><span>Source</span><strong>{modelInfo.training_data.source}</strong></li>
                    <li><span>Rows</span><strong>{modelInfo.training_data.rows.toLocaleString()}</strong></li>
                    <li><span>Features</span><strong>{modelInfo.training_data.features}</strong></li>
                    <li><span>Target</span><strong>{modelInfo.training_data.target}</strong></li>
                    <li><span>Class Balance</span><strong>{modelInfo.training_data.class_balance}</strong></li>
                  </ul>
                </div>

                <div className="mc-panel">
                  <h3 className="mc-panel-title">Known Limitations</h3>
                  <ul className="mc-limits">
                    {modelInfo.limitations.map((l, i) => <li key={i}>{l}</li>)}
                  </ul>
                </div>
              </>
            )}
          </section>
        )}

        <footer className="foot">
          EMPLOYEE EXIT PREDICTOR · RANDOM FOREST ENSEMBLE · LOCAL FULL-STACK ML
        </footer>
      </main>
    </div>
  );
}