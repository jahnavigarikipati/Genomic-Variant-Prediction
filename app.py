from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import numpy as np
import os
import json
import re

from dotenv import load_dotenv
from google import genai

# -------------------------------
# LOAD ENV + GEMINI CLIENT
# -------------------------------
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("Missing GEMINI_API_KEY in environment variables.")

client = genai.Client(api_key=GEMINI_API_KEY)

# -------------------------------
# INIT
# -------------------------------
app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# -------------------------------
# MODEL LOADING
# -------------------------------
# Checks the common filenames/folders so the app does not fail
# just because the model file name is slightly different.
POSSIBLE_MODEL_PATHS = [
    os.path.join(BASE_DIR, "xgboost_clinvar.pkl"),
    os.path.join(BASE_DIR, "xgboost_clinvar(5).pkl"),
    os.path.join(BASE_DIR, "xgboost_clinvar_final.pkl"),
    os.path.join(BASE_DIR, "models", "xgboost_clinvar.pkl"),
    os.path.join(BASE_DIR, "models", "xgboost_clinvar(5).pkl"),
    os.path.join(BASE_DIR, "models", "xgboost_clinvar_final.pkl"),
]

model_path = next((p for p in POSSIBLE_MODEL_PATHS if os.path.exists(p)), None)

if model_path is None:
    checked = "\n".join(POSSIBLE_MODEL_PATHS)
    raise FileNotFoundError(
        "No model file found.\n"
        "Checked these paths:\n"
        f"{checked}\n\n"
        "Put your .pkl model in the project folder or in a 'models' subfolder."
    )

model = joblib.load(model_path)
print(f"Loaded model from: {model_path}")

FEATURES = [
    "AF_EXAC", "AF_TGP", "AF_ESP",
    "CLNVI", "CLNDISDB", "CLNDN",
    "CADD_PHRED", "CADD_RAW"
]

# Clinical-risk threshold
# Replace with the best threshold from your notebook once finalized.
CLINICAL_THRESHOLD = 0.30

# Simple in-memory session store for local demo use
SESSION_DATA = {
    "default": {
        "features": {},
        "last_missing": [],
        "last_question": None
    }
}

# -------------------------------
# HELPERS
# -------------------------------
def parse_json_safely(text):
    if not text:
        raise ValueError("Empty response from Gemini")

    cleaned = text.strip()
    cleaned = cleaned.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        return json.loads(match.group(0))

    raise ValueError(f"Could not parse JSON from Gemini response: {text}")


def get_session(session_id="default"):
    if session_id not in SESSION_DATA:
        SESSION_DATA[session_id] = {
            "features": {},
            "last_missing": [],
            "last_question": None
        }
    return SESSION_DATA[session_id]


def reset_session(session_id="default"):
    SESSION_DATA[session_id] = {
        "features": {},
        "last_missing": [],
        "last_question": None
    }


def looks_noisy(user_text):
    text = user_text.lower().strip()

    if not text:
        return True

    strong_patterns = [
        r"\brare\b",
        r"\bcommon\b",
        r"\bfrequency\b",
        r"\bfreq\b",
        r"\bcadd\b",
        r"\bclinvar\b",
        r"\bdisease\b",
        r"\bdatabases?\b",
        r"\blinked\b",
        r"\bassociated\b",
        r"\bpathogenic\b",
        r"\bbenign\b",
        r"\bvariant\b",
        r"\bmutation\b",
        r"\bexac\b",
        r"\btgp\b",
        r"\besp\b",
        r"\bscore\b",
        r"\braw\b",
        r"\bcancer\b",
        r"\bsyndrome\b",
        r"\bcardiovascular\b",
        r"\bno disease links?\b",
        r"\bbreast cancer\b"
    ]

    if any(re.search(pattern, text) for pattern in strong_patterns):
        return False

    if re.search(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?", text):
        return False

    tokens = re.findall(r"[a-zA-Z0-9_+-]+", text)
    return len(tokens) > 18


def is_negative_reply(user_text):
    text = user_text.lower().strip()
    negative_phrases = [
        "no",
        "no i dont have",
        "no i don't have",
        "dont have",
        "don't have",
        "not available",
        "i dont know",
        "i don't know",
        "unknown",
        "no idea",
        "not sure"
    ]
    return text in negative_phrases


def extract_numeric_value(text):
    match = re.search(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?", text.lower())
    if match:
        return float(match.group(0))
    return None


def fill_defaults_for_missing(features, missing_fields):
    defaults = {
        "AF_EXAC": 0.005,
        "AF_TGP": 0.004,
        "AF_ESP": 0.003,
        "CLNVI": 0,
        "CLNDISDB": 0,
        "CLNDN": 0,
        "CADD_PHRED": 15,
        "CADD_RAW": 0.0
    }

    for f in missing_fields:
        if f not in features:
            features[f] = defaults.get(f, 0.0)

    return features


def validate_features(data):
    cleaned = {}

    defaults = {
        "AF_EXAC": 0.005,
        "AF_TGP": 0.004,
        "AF_ESP": 0.003,
        "CLNVI": 0,
        "CLNDISDB": 0,
        "CLNDN": 0,
        "CADD_PHRED": 15,
        "CADD_RAW": 0.0
    }

    merged = {}
    for f in FEATURES:
        merged[f] = data.get(f, defaults[f])

    cleaned["AF_EXAC"] = max(0.0, min(1.0, float(merged["AF_EXAC"])))
    cleaned["AF_TGP"] = max(0.0, min(1.0, float(merged["AF_TGP"])))
    cleaned["AF_ESP"] = max(0.0, min(1.0, float(merged["AF_ESP"])))

    cleaned["CLNVI"] = 1.0 if float(merged["CLNVI"]) >= 0.5 else 0.0
    cleaned["CLNDISDB"] = 1.0 if float(merged["CLNDISDB"]) >= 0.5 else 0.0
    cleaned["CLNDN"] = 1.0 if float(merged["CLNDN"]) >= 0.5 else 0.0

    cleaned["CADD_PHRED"] = max(0.0, min(99.0, float(merged["CADD_PHRED"])))
    cleaned["CADD_RAW"] = float(merged["CADD_RAW"])

    return cleaned


def classify_probability(prob, threshold=CLINICAL_THRESHOLD):
    prediction = "PATHOGENIC" if prob >= threshold else "BENIGN"
    decision_strength = abs(prob - threshold)
    return prediction, decision_strength


def predict_from_features(features):
    values = [features[f] for f in FEATURES]
    X = np.array([values])

    pathogenic_probability = float(model.predict_proba(X)[0][1])
    prediction, decision_strength = classify_probability(pathogenic_probability)

    return {
        "prediction": prediction,
        "pathogenic_probability": round(pathogenic_probability, 4),
        "decision_threshold": round(float(CLINICAL_THRESHOLD), 4),
        "decision_strength": round(float(decision_strength), 4)
    }


def llm_extract_or_ask(user_text, existing_features=None):
    existing_features = existing_features or {}

    try:
        prompt = f"""
You are an assistant that prepares inputs for a genomic variant XGBoost classifier.

Your job is NOT to classify the variant as benign or pathogenic.
Your job is ONLY to do one of these:

1. Return status "ready" with all 8 structured features
2. Return status "need_more_info" with:
   - any features that can already be extracted
   - missing_fields
   - a short follow-up question

The 8 features are:
AF_EXAC, AF_TGP, AF_ESP, CLNVI, CLNDISDB, CLNDN, CADD_PHRED, CADD_RAW

Existing known features from earlier conversation:
{json.dumps(existing_features)}

Strict rules:
- Reuse existing known features unless the new message clearly updates them
- Only update a feature if the new message gives better information
- Return "need_more_info" if important information is still missing
- Do NOT guess missing facts just from a gene name
- Ignore unrelated words completely
- If the input contains many unrelated or random words, return "need_more_info"

Clinical clue rules:
- A disease word alone is NOT enough
- Only set disease evidence to 1 if the user clearly states a relationship such as:
  "linked to breast cancer", "associated with syndrome", "listed in ClinVar", "found in disease database"

If status is "ready":
- AF values must be numbers between 0 and 1
- CLNVI, CLNDISDB, CLNDN must be 0 or 1
- CADD_PHRED and CADD_RAW must be numeric
- If user says "rare", you may use very small AF values like 0.00001
- If user says "common", you may use larger AF values like 0.1 or more
- If CADD_PHRED is known but CADD_RAW is missing, you may estimate:
  CADD_RAW = CADD_PHRED * 0.18 - 1.2

Return ONLY valid JSON.
No markdown.
No explanation outside JSON.

Format if ready:
{{
  "status": "ready",
  "features": {{
    "AF_EXAC": 0.00001,
    "AF_TGP": 0.00001,
    "AF_ESP": 0.00001,
    "CLNVI": 1,
    "CLNDISDB": 0,
    "CLNDN": 1,
    "CADD_PHRED": 32,
    "CADD_RAW": 4.5
  }}
}}

Format if more info needed:
{{
  "status": "need_more_info",
  "features": {{
    "AF_EXAC": 0.00001,
    "AF_TGP": 0.00001,
    "AF_ESP": 0.00001,
    "CADD_PHRED": 32
  }},
  "missing_fields": ["CLNVI", "CLNDISDB", "CLNDN", "CADD_RAW"],
  "follow_up_question": "Is this variant listed in ClinVar or clearly linked to a disease?"
}}

User input:
{user_text}
"""

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        parsed = parse_json_safely(response.text)
        return parsed

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }


def llm_explain_prediction(features, prediction, pathogenic_probability, threshold):
    try:
        prompt = f"""
You are explaining the output of a genomic variant ML model to a non-expert user.

The prediction is already decided by XGBoost.
Do not change it.

Prediction: {prediction}
Pathogenic probability: {pathogenic_probability}
Decision threshold: {threshold}
Features: {json.dumps(features)}

Write valid JSON only in this format:
{{
  "explanation": "short explanation in plain English",
  "next_steps": [
    "step 1",
    "step 2",
    "step 3"
  ],
  "disclaimer": "short safety disclaimer"
}}

Rules:
- Keep explanation short and easy to understand
- Mention that rarity, CADD score, and disease/ClinVar evidence can influence the result
- Mention that the tool uses a clinical-risk threshold that favors catching potentially pathogenic variants
- Do not call this a diagnosis
- Next steps should be practical and safe
"""

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        parsed = parse_json_safely(response.text)
        return parsed

    except Exception:
        return {
            "explanation": (
                "This result is based on the variant pattern, especially rarity, damage-related "
                "score information, and disease-linked evidence. The decision threshold is set "
                "to be more cautious about missing potentially pathogenic variants."
            ),
            "next_steps": [
                "Review the result with a clinician or genetic counselor.",
                "Verify the exact variant details from your report.",
                "Check trusted sources such as ClinVar if available."
            ],
            "disclaimer": (
                "This tool provides a model-based estimate for decision support and is not a medical diagnosis."
            )
        }


def handle_followup_reply(user_text, session):
    text = user_text.lower().strip()
    features = session["features"]
    missing = session["last_missing"]

    if not missing:
        return None

    if is_negative_reply(text):
        features = fill_defaults_for_missing(features, missing)
        session["features"] = features
        session["last_missing"] = []
        session["last_question"] = None
        return {"status": "ready", "features": features}

    if len(missing) == 1:
        field = missing[0]
        numeric_value = extract_numeric_value(text)

        if numeric_value is not None:
            features[field] = numeric_value
            session["features"] = features

            remaining = [f for f in FEATURES if f not in features]

            if "CADD_RAW" in remaining and "CADD_PHRED" in features:
                features["CADD_RAW"] = float(features["CADD_PHRED"]) * 0.18 - 1.2
                session["features"] = features
                remaining = [f for f in FEATURES if f not in features]

            if not remaining:
                session["last_missing"] = []
                session["last_question"] = None
                return {"status": "ready", "features": features}

    return None


# -------------------------------
# ROUTES
# -------------------------------
@app.route("/")
def home():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/chat")
def chat():
    return send_from_directory(BASE_DIR, "chatbot.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data:
            return jsonify({"error": "No input data received"}), 400

        validated = validate_features(data)
        result = predict_from_features(validated)

        return jsonify({
            "prediction": result["prediction"],
            "pathogenic_probability": result["pathogenic_probability"],
            "decision_threshold": result["decision_threshold"],
            "decision_strength": result["decision_strength"],
            "features": validated
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/test-gemini")
def test_gemini():
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents="Reply with exactly these words: Gemini connection successful."
        )

        return jsonify({
            "message": response.text
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


@app.route("/reset-session", methods=["POST"])
def reset_user_session():
    reset_session("default")
    return jsonify({"message": "Session reset successful"})


@app.route("/chat-analyze", methods=["POST"])
def chat_analyze():
    try:
        data = request.get_json()
        user_text = data.get("text", "").strip()
        session_id = "default"
        session = get_session(session_id)

        if not user_text:
            return jsonify({"error": "No input text provided"}), 400

        followup_result = handle_followup_reply(user_text, session)
        if followup_result:
            features = validate_features(followup_result["features"])
            result = predict_from_features(features)

            explanation_data = llm_explain_prediction(
                features=features,
                prediction=result["prediction"],
                pathogenic_probability=result["pathogenic_probability"],
                threshold=result["decision_threshold"]
            )

            session["features"] = {}
            session["last_missing"] = []
            session["last_question"] = None

            return jsonify({
                "status": "predicted",
                "prediction": result["prediction"],
                "pathogenic_probability": result["pathogenic_probability"],
                "decision_threshold": result["decision_threshold"],
                "decision_strength": result["decision_strength"],
                "features": features,
                "explanation": explanation_data.get("explanation", ""),
                "next_steps": explanation_data.get("next_steps", []),
                "disclaimer": explanation_data.get("disclaimer", "")
            })

        result = llm_extract_or_ask(user_text, session["features"])

        if result.get("status") == "error":
            return jsonify(result), 500

        if result.get("status") == "need_more_info":
            partial_features = result.get("features", {})
            if partial_features:
                session["features"].update(partial_features)

            session["last_missing"] = result.get("missing_fields", [])
            session["last_question"] = result.get("follow_up_question")

            if not partial_features and looks_noisy(user_text):
                result["follow_up_question"] = (
                    "I could not extract enough variant details from that message. Please mention things like "
                    "whether the variant is rare or common, any frequency value, any CADD score, whether it is "
                    "in ClinVar, and whether it is linked to a disease."
                )
                session["last_question"] = result["follow_up_question"]

            return jsonify(result)

        if result.get("status") == "ready":
            extracted_features = result.get("features", {})
            session["features"].update(extracted_features)

            features = validate_features(session["features"])
            prediction_result = predict_from_features(features)

            explanation_data = llm_explain_prediction(
                features=features,
                prediction=prediction_result["prediction"],
                pathogenic_probability=prediction_result["pathogenic_probability"],
                threshold=prediction_result["decision_threshold"]
            )

            session["features"] = {}
            session["last_missing"] = []
            session["last_question"] = None

            return jsonify({
                "status": "predicted",
                "prediction": prediction_result["prediction"],
                "pathogenic_probability": prediction_result["pathogenic_probability"],
                "decision_threshold": prediction_result["decision_threshold"],
                "decision_strength": prediction_result["decision_strength"],
                "features": features,
                "explanation": explanation_data.get("explanation", ""),
                "next_steps": explanation_data.get("next_steps", []),
                "disclaimer": explanation_data.get("disclaimer", "")
            })

        return jsonify({
            "status": "error",
            "message": "Unexpected Gemini response format"
        }), 500

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# -------------------------------
# RUN SERVER
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)