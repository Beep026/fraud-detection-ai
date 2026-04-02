import { useState } from "react";
import "./App.css";

function App() {
  const [activeTab, setActiveTab] = useState("text");
  const [textInput, setTextInput] = useState("");
  const [file, setFile] = useState(null);
  const [transactionData, setTransactionData] = useState({
    amount: "",
    oldbalanceOrg: "",
    newbalanceOrig: "",
    type: "TRANSFER",
  });
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  // 🔹 TEXT / EMAIL PREDICTION
  const handleTextSubmit = async () => {
    if (!textInput.trim()) {
      alert("Please enter some text to analyze!");
      return;
    }
    setLoading(true);
    try {
      const res = await fetch("http://127.0.0.1:8000/predict/text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: textInput }),
      });
      const data = await res.json();
      setResult(data);
    } catch (err) {
      console.error(err);
      alert("Error connecting to backend");
    } finally {
      setLoading(false);
    }
  };

  // 🔹 IMAGE / SCREENSHOT PREDICTION
  const handleFileSubmit = async () => {
    if (!file) {
      alert("Please choose an image file!");
      return;
    }
    setLoading(true);
    const formData = new FormData();
    formData.append("image", file);
    try {
      const res = await fetch("http://127.0.0.1:8000/predict_image", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      setResult(data);
    } catch (err) {
      console.error(err);
      alert("Error connecting to backend");
    } finally {
      setLoading(false);
    }
  };

  // 🔹 TRANSACTION FRAUD PREDICTION
  const handleTransactionSubmit = async () => {
    if (
      !transactionData.amount ||
      !transactionData.oldbalanceOrg ||
      !transactionData.newbalanceOrig
    ) {
      alert("Please fill all fields!");
      return;
    }

    setLoading(true);
    try {
      const res = await fetch("http://127.0.0.1:8000/predict_transaction", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(transactionData),
      });
      const data = await res.json();
      setResult(data);
    } catch (err) {
      console.error(err);
      alert("Error connecting to backend");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="App">
      <h1>🕵️ Fraud Detection AI Dashboard</h1>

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

      {/* === Text / Screenshot Tab === */}
      {activeTab === "text" && (
        <div className="form">
          <textarea
            rows="4"
            placeholder="Type or paste suspicious text here..."
            value={textInput}
            onChange={(e) => setTextInput(e.target.value)}
          ></textarea>

          <button onClick={handleTextSubmit}>
            {loading ? "Analyzing..." : "Analyze Text"}
          </button>

          <h3>OR Upload Screenshot</h3>

          <input
            type="file"
            accept="image/*"
            onChange={(e) => setFile(e.target.files[0])}
          />
          <button onClick={handleFileSubmit}>
            {loading ? "Analyzing Image..." : "Analyze Screenshot"}
          </button>
        </div>
      )}

      {/* === Transaction Tab === */}
      {activeTab === "transaction" && (
        <div className="form">
          <h3>Enter Transaction Details</h3>
          <input
            type="number"
            placeholder="Transaction Amount"
            value={transactionData.amount}
            onChange={(e) =>
              setTransactionData({ ...transactionData, amount: e.target.value })
            }
          />
          <input
            type="number"
            placeholder="Old Balance (Sender)"
            value={transactionData.oldbalanceOrg}
            onChange={(e) =>
              setTransactionData({
                ...transactionData,
                oldbalanceOrg: e.target.value,
              })
            }
          />
          <input
            type="number"
            placeholder="New Balance (Sender)"
            value={transactionData.newbalanceOrig}
            onChange={(e) =>
              setTransactionData({
                ...transactionData,
                newbalanceOrig: e.target.value,
              })
            }
          />
          <select
            value={transactionData.type}
            onChange={(e) =>
              setTransactionData({ ...transactionData, type: e.target.value })
            }
          >
            <option value="TRANSFER">TRANSFER</option>
            <option value="CASH_OUT">CASH_OUT</option>
            <option value="PAYMENT">PAYMENT</option>
            <option value="DEBIT">DEBIT</option>
          </select>

          <button onClick={handleTransactionSubmit}>
            {loading ? "Analyzing Transaction..." : "Analyze Transaction"}
          </button>
        </div>
      )}

      {/* === Result Box === */}
      {result && (
        <div className="result-box">
          <h3>🧠 Prediction Result:</h3>
          <p>
            <strong>Prediction:</strong> {result.prediction}
          </p>
          {result.confidence && (
            <p>
              <strong>Confidence:</strong>{" "}
              {Number(result.confidence).toFixed(2)}%
            </p>
          )}
        </div>
      )}
    </div>
  );
}

export default App;
