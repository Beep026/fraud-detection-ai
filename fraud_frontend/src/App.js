import React, { useState } from "react";
import "./App.css";

function App() {
  const [activeTab, setActiveTab] = useState("text");
  const [textInput, setTextInput] = useState("");
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const analyzeText = async () => {
    if (!textInput.trim()) return;
    setLoading(true);
    const formData = new FormData();
    formData.append("text", textInput);

    try {
      const res = await fetch("http://127.0.0.1:8000/predict/text", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      setResult(data);
    } catch (err) {
      console.error("Error analyzing text:", err);
    } finally {
      setLoading(false);
    }
  };

  const analyzeScreenshot = async () => {
    if (!file) return;
    setLoading(true);
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("http://127.0.0.1:8000/predict/screenshot", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      setResult(data);
    } catch (err) {
      console.error("Error analyzing screenshot:", err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="App">
      <h1>🕵️‍♂️ Fraud Detection AI Dashboard</h1>

      <div className="tabs">
        <button
          className={activeTab === "transaction" ? "active" : ""}
          onClick={() => setActiveTab("transaction")}
        >
          Transaction Detector
        </button>
        <button
          className={activeTab === "text" ? "active" : ""}
          onClick={() => setActiveTab("text")}
        >
          Text / Screenshot Detector
        </button>
      </div>

      {activeTab === "text" && (
        <div className="detector">
          <textarea
            rows="6"
            placeholder="Paste message text here..."
            value={textInput}
            onChange={(e) => setTextInput(e.target.value)}
          ></textarea>

          <button onClick={analyzeText} disabled={loading}>
            {loading ? "Analyzing..." : "Analyze Text"}
          </button>

          <h3>OR Upload Screenshot</h3>
          <input type="file" onChange={(e) => setFile(e.target.files[0])} />
          <button onClick={analyzeScreenshot} disabled={loading}>
            {loading ? "Analyzing..." : "Analyze Screenshot"}
          </button>
        </div>
      )}

      {result && (
        <div className="result">
          <h2>🧠 Prediction Result:</h2>
          <p><b>Prediction:</b> {result.prediction}</p>
          {result.confidence && (
            <p><b>Confidence:</b> {(result.confidence * 100).toFixed(2)}%</p>
          )}
        </div>
      )}
    </div>
  );
}

export default App;



