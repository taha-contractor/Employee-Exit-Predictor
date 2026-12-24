import { useState, useEffect } from "react";
import axios from "axios";
import "./App.css";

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
          {["predict", "history", "model"].map((v) => (
            <button
              key={v}
              className={view === v ? "tab active" : "tab"}
              onClick={() => setView(v)}
            >
              {v === "predict" ? "Predict" : v === "history" ? "History" : "Model Card"}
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
          <h2 className="section-title">Model Card</h2>
          {!modelInfo ? (
            <p className="muted">/model-info endpoint not added yet.</p>
          ) : (
            <>
              <div className="kv-grid">
                <div><span>Model</span><strong>{modelInfo.model}</strong></div>
                <div><span>CV ROC-AUC</span><strong>{modelInfo.cv_roc_auc}</strong></div>
                <div><span>Test ROC-AUC</span><strong>{modelInfo.test_roc_auc}</strong></div>
                <div><span>Precision (left)</span><strong>{modelInfo.precision_left}</strong></div>
                <div><span>Recall (left)</span><strong>{modelInfo.recall_left}</strong></div>
                <div><span>F1 (left)</span><strong>{modelInfo.f1_left}</strong></div>
              </div>
              <h3>Feature importance</h3>
              <ul className="imp-list">
                {Object.entries(modelInfo.feature_importance).map(([k, v]) => (
                  <li key={k}><span>{k}</span><strong>{v}</strong></li>
                ))}
              </ul>
              <h3>Limitations</h3>
              <ul className="lim-list">
                {modelInfo.limitations.map((l, i) => <li key={i}>{l}</li>)}
              </ul>
            </>
          )}
        </main>
      )}

      <footer className="foot">
        <span>Model: Tuned Random Forest · Test ROC-AUC 0.992</span>
      </footer>
    </div>
  );
}