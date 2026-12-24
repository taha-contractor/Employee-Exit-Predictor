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

export default function App() {
  const [view, setView] = useState("predict");
  const [form, setForm] = useState(initial);
  const [result, setResult] = useState(null);
  const [drivers, setDrivers] = useState([]);
  const [history, setHistory] = useState([]);
  const [modelInfo, setModelInfo] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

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
      setError("Prediction failed. Is the backend running on :8000?");
    } finally {
      setLoading(false);
    }
  };

  const loadHistory = async () => {
    try {
      const res = await axios.get(`${API}/history`);
      setHistory(Array.isArray(res.data) ? res.data : []);
    } catch {
      setHistory([]);
    }
  };

  const [batchResult, setBatchResult] = useState(null);
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchError, setBatchError] = useState("");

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
      if (res.data.error) {
        setBatchError(res.data.error);
      } else {
        setBatchResult(res.data);
      }
    } catch {
      setBatchError("Batch upload failed. Is the backend running on :8000?");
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

  const [analytics, setAnalytics] = useState(null);

  const loadAnalytics = async () => {
    try {
      const res = await axios.get(`${API}/analytics`);
      setAnalytics(res.data);
    } catch {
      setAnalytics(null);
    }
  };

  const loadModelInfo = async () => {
    try {
      const res = await axios.get(`${API}/model-info`);
      setModelInfo(res.data);
    } catch {
      setModelInfo(null);
    }
  };

  useEffect(() => {
    if (view === "history") loadHistory();
    if (view === "model") loadModelInfo();
    if (view === "dashboard") loadAnalytics();
  }, [view]);

  const riskClass =
    result?.risk_label === "High"
      ? "risk-high"
      : result?.risk_label === "Medium"
        ? "risk-medium"
        : "risk-low";

  return (
    <div className="page">
      <header className="hero">
        <h1>HR Attrition Predictor</h1>
        <p>
          Enter employee details to estimate exit risk with the tuned Random Forest
          model (AUC 0.992).
        </p>
        <nav className="tabs">
          {["predict", "batch", "dashboard", "history", "model"].map((v) => (
            <button
              key={v}
              className={view === v ? "tab active" : "tab"}
              onClick={() => setView(v)}
            >
              {v === "predict" ? "Predict"
                : v === "batch" ? "Batch"
                  : v === "dashboard" ? "Dashboard"
                    : v === "history" ? "History" : "Model Card"}
            </button>
          ))}
        </nav>
      </header>

      {view === "predict" && (
        <main className="card">
          <form onSubmit={submit} className="grid">
            <label>
              Satisfaction level
              <input name="satisfaction_level" type="number" step="0.01" min="0" max="1"
                value={form.satisfaction_level} onChange={update} />
            </label>

            <label>
              Last evaluation
              <input name="last_evaluation" type="number" step="0.01" min="0" max="1"
                value={form.last_evaluation} onChange={update} />
            </label>

            <label>
              Number of projects
              <input name="number_project" type="number" min="1" max="20"
                value={form.number_project} onChange={update} />
            </label>

            <label>
              Average monthly hours
              <input name="average_monthly_hours" type="number" min="50" max="400"
                value={form.average_monthly_hours} onChange={update} />
            </label>

            <label>
              Time at company (years)
              <input name="time_spend_company" type="number" min="1" max="20"
                value={form.time_spend_company} onChange={update} />
            </label>

            <label>
              Department
              <select name="department" value={form.department} onChange={update}>
                {DEPARTMENTS.map((d) => <option key={d}>{d}</option>)}
              </select>
            </label>

            <label>
              Salary
              <select name="salary" value={form.salary} onChange={update}>
                <option>low</option><option>medium</option><option>high</option>
              </select>
            </label>

            <label className="checkbox">
              Work accident
              <input name="work_accident" type="checkbox"
                checked={form.work_accident === 1}
                onChange={(e) =>
                  setForm((f) => ({ ...f, work_accident: e.target.checked ? 1 : 0 }))} />
            </label>

            <label className="checkbox">
              Promoted in last 5 years
              <input name="promotion_last_5years" type="checkbox"
                checked={form.promotion_last_5years === 1}
                onChange={(e) =>
                  setForm((f) => ({ ...f, promotion_last_5years: e.target.checked ? 1 : 0 }))} />
            </label>

            <div className="actions">
              <button type="submit" disabled={loading}>
                {loading ? "Predicting…" : "Predict Exit Risk"}
              </button>
            </div>
          </form>

          {error && <div className="error">{error}</div>}

          {result && (
            <div className={`result ${riskClass}`}>
              <div className="result-row">
                <span>Prediction</span>
                <strong>{result.will_leave ? "Will Leave" : "Will Stay"}</strong>
              </div>
              <div className="result-row">
                <span>Probability</span>
                <strong>{(result.probability * 100).toFixed(1)}%</strong>
              </div>
              <div className="result-row">
                <span>Risk level</span>
                <strong>{result.risk_label}</strong>
              </div>
            </div>
          )}

          {drivers.length > 0 && (
            <div className="drivers">
              <h3>Why this prediction (SHAP)</h3>
              {drivers.map((d) => {
                const pct = Math.min(Math.abs(d.impact) * 200, 100);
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
        </main>
      )}

      {view === "batch" && (
        <main className="card">
          <h2 className="section-title">Batch Prediction (CSV Upload)</h2>
          <p className="muted" style={{ marginBottom: 16 }}>
            Upload a CSV with columns: satisfaction_level, last_evaluation,
            number_project, average_monthly_hours, time_spend_company,
            work_accident, promotion_last_5years, department, salary.
          </p>

          <div className="batch-upload">
            <input
              type="file"
              accept=".csv"
              onChange={handleBatch}
              disabled={batchLoading}
            />
            {batchLoading && <span className="muted">Scoring…</span>}
          </div>

          {batchError && <div className="error">{batchError}</div>}

          {batchResult && (
            <>
              <div className="kpi-row">
                <div className="kpi"><span>Rows scored</span><strong>{batchResult.rows}</strong></div>
                <div className="kpi"><span>High risk</span><strong>{batchResult.high_risk}</strong></div>
                <div className="kpi"><span>Medium risk</span><strong>{batchResult.medium_risk}</strong></div>
                <div className="kpi"><span>Low risk</span><strong>{batchResult.low_risk}</strong></div>
              </div>

              <div className="actions">
                <button type="button" onClick={downloadBatchCsv}>
                  Download results CSV
                </button>
              </div>
            </>
          )}
        </main>
      )}

      {view === "dashboard" && (
        <main className="card">
          <h2 className="section-title">Analytics Dashboard</h2>
          {!analytics || analytics.total === 0 ? (
            <p className="muted">
              No predictions yet. Run a few predictions first to see charts.
            </p>
          ) : (
            <>
              <div className="kpi-row">
                <div className="kpi"><span>Total predictions</span><strong>{analytics.total}</strong></div>
                <div className="kpi"><span>Avg exit probability</span><strong>{(analytics.avg_probability * 100).toFixed(1)}%</strong></div>
                <div className="kpi"><span>High-risk count</span><strong>{analytics.risk_distribution.find(r => r.name === "High")?.value ?? 0}</strong></div>
              </div>

              <div className="chart-grid">
                <div className="chart-card">
                  <h3>Risk distribution</h3>
                  <ResponsiveContainer width="100%" height={240}>
                    <PieChart>
                      <Pie data={analytics.risk_distribution} dataKey="value"
                        nameKey="name" outerRadius={85} label>
                        {analytics.risk_distribution.map((_, i) => {
                          const colors = ["#16a34a", "#f59e0b", "#ef4444"];
                          return <Cell key={i} fill={colors[i % 3]} />;
                        })}
                      </Pie>
                      <Tooltip />
                    </PieChart>
                  </ResponsiveContainer>
                </div>

                <div className="chart-card">
                  <h3>Predictions by department</h3>
                  <ResponsiveContainer width="100%" height={240}>
                    <BarChart data={analytics.by_department}>
                      <CartesianGrid stroke="#26304d" vertical={false} />
                      <XAxis dataKey="department" tick={{ fontSize: 11, fill: "#9aa6c4" }} />
                      <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: "#9aa6c4" }} />
                      <Tooltip contentStyle={{ background: "#141a2e", border: "1px solid #26304d", borderRadius: 8 }} />
                      <Bar dataKey="count" fill="#5b8cff" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="chart-card" style={{ marginTop: 16 }}>
                <h3>Probability trend (last 20)</h3>
                <ResponsiveContainer width="100%" height={220}>
                  <LineChart data={analytics.trend}>
                    <CartesianGrid stroke="#26304d" vertical={false} />
                    <XAxis dataKey="time" tick={{ fontSize: 11, fill: "#9aa6c4" }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: "#9aa6c4" }} />
                    <Tooltip contentStyle={{ background: "#141a2e", border: "1px solid #26304d", borderRadius: 8 }} />
                    <Line type="monotone" dataKey="probability" stroke="#8a5bff" strokeWidth={2} dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </>
          )}
        </main>
      )}

      {view === "history" && (
        <main className="card">
          <h2 className="section-title">Prediction History</h2>
          {history.length === 0 ? (
            <p className="muted">No history yet (or /history endpoint not added).</p>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Time</th><th>Sat.</th><th>Hours</th><th>Tenure</th>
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
        </main>
      )}

      {view === "model" && (
        <main className="card">
          {!modelInfo ? (
            <p className="muted">/model-info endpoint not available.</p>
          ) : (
            <div className="mc">
              {/* Header */}
              <div className="mc-header">
                <div>
                  <div className="mc-badge">Production Model</div>
                  <h2 className="mc-title">{modelInfo.model}</h2>
                  <p className="mc-subtitle">{modelInfo.algorithm}</p>
                </div>
                <div className="mc-auc">
                  <span>Test ROC-AUC</span>
                  <strong>{modelInfo.metrics.test_roc_auc}</strong>
                </div>
              </div>

              {/* Metric cards */}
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

              {/* Two-column: Feature importance + Confusion matrix */}
              <div className="mc-grid">
                <div className="mc-panel mc-panel-full">
                  <h3 className="mc-panel-title">Feature Importance</h3>
                  <ResponsiveContainer width="100%" height={420}>
                    <BarChart
                      data={modelInfo.feature_importance}
                      layout="vertical"
                      margin={{ top: 8, right: 30, bottom: 8, left: 10 }}
                      barCategoryGap="18%"
                    >
                      <CartesianGrid stroke="#26304d" horizontal={false} />
                      <XAxis type="number" domain={[0, "dataMax"]} tick={{ fontSize: 11, fill: "#9aa6c4" }} />
                      <YAxis
                        type="category"
                        dataKey="feature"
                        width={170}
                        interval={0}
                        tick={{ fontSize: 11, fill: "#e8ecf8" }}
                        tickFormatter={(v) =>
                          v.replace("num__", "").replace("cat__", "").replace("department_", "dept_")
                        }
                      />
                      <Tooltip
                        cursor={{ fill: "rgba(91,140,255,0.12)" }}
                        contentStyle={{
                          background: "#141a2e",
                          border: "1px solid #26304d",
                          borderRadius: 8,
                          color: "#e8ecf8",
                        }}
                      />
                      <Bar
                        dataKey="importance"
                        fill="url(#barGradient)"
                        radius={[0, 6, 6, 0]}
                        activeBar={{ fill: "#a78bfa" }}
                      >
                        <defs>
                          <linearGradient id="barGradient" x1="0" y1="0" x2="1" y2="0">
                            <stop offset="0%" stopColor="#5b8cff" />
                            <stop offset="100%" stopColor="#8a5bff" />
                          </linearGradient>
                        </defs>
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>

                <div className="mc-panel mc-panel-full">
                  <h3 className="mc-panel-title">Confusion Matrix (Test Set)</h3>

                  <div className="cm-wrap">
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
                  </div>

                  <p className="mc-note">
                    Only <strong>29</strong> leavers missed out of <strong>714</strong>; only{" "}
                    <strong>5</strong> false alarms out of <strong>2,286</strong> stayers.
                  </p>
                </div>
              </div>

              {/* Training data + Limitations */}
              <div className="mc-grid">
                <div className="mc-panel">
                  <h3 className="mc-panel-title">Training Data</h3>
                  <ul className="mc-list">
                    <li><span>Source</span><strong>{modelInfo.training_data.source}</strong></li>
                    <li><span>Rows</span><strong>{modelInfo.training_data.rows.toLocaleString()}</strong></li>
                    <li><span>Features</span><strong>{modelInfo.training_data.features}</strong></li>
                    <li><span>Target</span><strong>{modelInfo.training_data.target}</strong></li>
                    <li><span>Class balance</span><strong>{modelInfo.training_data.class_balance}</strong></li>
                  </ul>
                </div>

                <div className="mc-panel">
                  <h3 className="mc-panel-title">Limitations</h3>
                  <ul className="mc-limits">
                    {modelInfo.limitations.map((l, i) => (
                      <li key={i}>{l}</li>
                    ))}
                  </ul>
                </div>
              </div>
            </div>
          )}
        </main>
      )}

      <footer className="foot">
        <span>Model: Tuned Random Forest · Test ROC-AUC 0.992</span>
      </footer>
    </div>
  );
}