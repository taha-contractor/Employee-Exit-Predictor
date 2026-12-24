import { useState } from "react";
import axios from "axios";
import "./App.css";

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
  const [form, setForm] = useState(initial);
  const [result, setResult] = useState(null);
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
    try {
      const res = await axios.post("http://localhost:8000/predict", form);
      setResult(res.data);
    } catch (err) {
      setError("Prediction failed. Is the backend running on :8000?");
    } finally {
      setLoading(false);
    }
  };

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
        <p>Enter employee details to estimate exit risk with the tuned Random Forest model (AUC 0.992).</p>
      </header>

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
                   onChange={(e) => setForm((f) => ({ ...f, work_accident: e.target.checked ? 1 : 0 }))} />
          </label>

          <label className="checkbox">
            Promoted in last 5 years
            <input name="promotion_last_5years" type="checkbox"
                   checked={form.promotion_last_5years === 1}
                   onChange={(e) => setForm((f) => ({ ...f, promotion_last_5years: e.target.checked ? 1 : 0 }))} />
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
      </main>

      <footer className="foot">
        <span>Model: Tuned Random Forest · Test ROC-AUC 0.992</span>
      </footer>
    </div>
  );
}