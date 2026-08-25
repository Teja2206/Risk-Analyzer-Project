import io
import os
import pickle
import re
import category_encoders as ce
import docx
import pandas as pd
from flask import Flask, jsonify, render_template, request
from pypdf import PdfReader
from scipy.sparse import hstack

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_risk_analysis_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")
TARGET_ENC_PATH = os.path.join(BASE_DIR, "target_encoder.pkl")

model, tfidf, target_enc = None, None, None

try:
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        if not hasattr(model, "_effective_probability"):
            model._effective_probability = getattr(model, "probability", False)

    if os.path.exists(VECTORIZER_PATH):
        with open(VECTORIZER_PATH, "rb") as f:
            tfidf = pickle.load(f)

    if os.path.exists(TARGET_ENC_PATH):
        with open(TARGET_ENC_PATH, "rb") as f:
            target_enc = pickle.load(f)

    print("✅ All artifacts loaded successfully!")
except Exception as e:
    print(f"❌ Error loading pickle files: {e}")

RISK_MAPPING = {0: "LOW", 1: "MEDIUM", 2: "HIGH"}
RECOMMENDATIONS = {
    "HIGH": "⚠️ High Risk: Contains severe liabilities, unilateral remedies, or strict constraints.",
    "MEDIUM": "⚡ Moderate Risk: Standard legal obligation. Verify notice periods, caps, and deliverables.",
    "LOW": "✅ Low Risk: Standard contractual clause with minimal liability exposure.",
}

# Heuristic category tagger if document clauses don't supply one explicitly
COMMON_CATEGORIES = {
    "indemnif": "Indemnification",
    "terminat": "Termination",
    "liabilit": "Limitation of Liability",
    "governing law": "Governing Law",
    "confidential": "Confidentiality",
    "warrant": "Warranty",
    "intellectual property": "Intellectual Property",
    "severability": "Severability",
    "force majeure": "Force Majeure",
    "assignment": "Assignment",
}


def infer_clause_type(text):
    lowered = text.lower()
    for keyword, cat_name in COMMON_CATEGORIES.items():
        if keyword in lowered:
            return cat_name
    return "General / Miscellaneous"


def extract_text_from_file(file_storage):
    filename = file_storage.filename.lower()
    
    # Read bytes and reset pointer
    file_bytes = file_storage.read()
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")
        
    stream = io.BytesIO(file_bytes)
    stream.seek(0)  # Reset pointer to start of stream

    text = ""
    if filename.endswith(".pdf"):
        reader = PdfReader(stream)
        text_pages = []
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text_pages.append(extracted)
        text = "\n".join(text_pages)
        
    elif filename.endswith(".docx"):
        doc = docx.Document(stream)
        text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
        
    elif filename.endswith(".txt"):
        text = stream.getvalue().decode("utf-8", errors="ignore")
    else:
        raise ValueError("Unsupported file type. Upload .pdf, .docx, or .txt")

    # Clean up whitespace
    raw_blocks = re.split(r"\n\s*\n+", text)
    clauses = [b.strip().replace("\n", " ") for b in raw_blocks if len(b.strip()) > 15]
    
    return clauses


def predict_single_clause(clause_text, clause_type):
    X_text = tfidf.transform([clause_text])
    type_df = pd.DataFrame([{"clause_type": clause_type}])
    X_type = target_enc.transform(type_df)
    X_comb = hstack([X_text, X_type.values])

    raw_pred = model.predict(X_comb)[0]
    if isinstance(raw_pred, (int, float)):
        risk = RISK_MAPPING.get(int(raw_pred), "UNKNOWN")
    else:
        risk = str(raw_pred).upper()

    return {
        "clause_type": clause_type,
        "clause_text": clause_text,
        "risk_level": risk,
        "recommendation": RECOMMENDATIONS.get(risk, "Review details."),
    }


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    if not model or not tfidf or not target_enc:
        return jsonify({"success": False, "error": "Model files missing on server."})

    try:
        # Scenario A: File Upload
        if "file" in request.files and request.files["file"].filename != "":
            file = request.files["file"]
            clauses = extract_text_from_file(file)

            if not clauses:
                return jsonify({"success": False, "error": "No readable contract clauses detected in document."})

            results = []
            counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}

            for clause in clauses:
                c_type = infer_clause_type(clause)
                res = predict_single_clause(clause, c_type)
                results.append(res)
                if res["risk_level"] in counts:
                    counts[res["risk_level"]] += 1

            # Overall contract risk determination
            overall = "LOW"
            if counts["HIGH"] > 0:
                overall = "HIGH"
            elif counts["MEDIUM"] > 0:
                overall = "MEDIUM"

            return jsonify({
                "success": True,
                "mode": "document",
                "filename": file.filename,
                "total_clauses": len(results),
                "counts": counts,
                "overall_risk": overall,
                "clauses": results,
            })

        # Scenario B: Manual Single-Clause Input
        data = request.form if request.form else request.get_json() or {}
        clause_text = data.get("clause_text", "").strip()
        clause_type = data.get("clause_type", "").strip()

        if not clause_text or not clause_type:
            return jsonify({"success": False, "error": "Please provide both Clause Type and Clause Text or upload a file."})

        single_result = predict_single_clause(clause_text, clause_type)
        return jsonify({"success": True, "mode": "single", **single_result})

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
