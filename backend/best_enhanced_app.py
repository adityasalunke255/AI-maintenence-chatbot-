from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
try:
    from flask_migrate import Migrate
except Exception:
    Migrate = None
from datetime import datetime
import requests
import json
import os
from sqlalchemy.exc import OperationalError
from sqlalchemy import text as _sql_text
from dotenv import load_dotenv
import base64
import io
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import logging
import re as _re
import difflib
import random
from typing import Dict, List, Optional, Tuple
import joblib  # for loading local intent gate model
import time
import traceback
import csv
import smtplib
import ssl
from email.message import EmailMessage

load_dotenv()

# Configure logging
import sys
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Configure AI APIs
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY', 'AIzaSyA2NPb70mVdhzAhKDFlL8yrT_-xbGI10q0')
DEEPSEEK_API_KEY = os.getenv('DEEPSEEK_API_KEY', 'sk-6a383b75465147608d3bb7693ca40cb4')
AI_PROVIDER = os.getenv('AI_PROVIDER', 'none').lower()
ADMIN_TOKEN = os.getenv('ADMIN_TOKEN')
AUTO_GATE_SELF_TRAIN = os.getenv('AUTO_GATE_SELF_TRAIN', 'false').lower() in ('1','true','yes')
SELF_TRAIN_THRESHOLD = float(os.getenv('SELF_TRAIN_THRESHOLD', '0.95'))
SELF_TRAIN_DAILY_CAP = int(os.getenv('SELF_TRAIN_DAILY_CAP', '100'))
GATE_MODEL_PATH = os.getenv('GATE_MODEL_PATH', os.path.join(os.path.dirname(__file__), '..', 'models', 'intent_gate.pkl'))
DEFAULT_GATE_THRESHOLD = float(os.getenv('GATE_THRESHOLD', '0.85'))
STABILITY_API_KEY = os.getenv('STABILITY_API_KEY', 'sk-bGu7Mv2IitdFGtDWab5LtoLj9NypXnAbnVyD9aw7jTH3XT4T')

app = Flask(__name__)
CORS(app)

# Resolve project root and data/log paths regardless of where the app is launched from
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
BACKEND_DIR = os.path.dirname(__file__)

# Database configuration (force absolute path for sqlite to avoid mismatched files)
_default_db_path = os.path.join(PROJECT_ROOT, 'instance', 'maintenance_bot.db')
_env_db_uri = os.getenv('DATABASE_URL')
if _env_db_uri:
    db_uri = _env_db_uri
else:
    db_uri = f"sqlite:///{_default_db_path}"

# Normalize sqlite path to absolute and ensure directory exists
try:
    if db_uri.startswith('sqlite:///'):
        db_file = db_uri.replace('sqlite:///', '')
        if not os.path.isabs(db_file):
            db_file = os.path.join(PROJECT_ROOT, db_file)
        db_file = os.path.abspath(db_file)
        os.makedirs(os.path.dirname(db_file), exist_ok=True)
        normalized_uri = f"sqlite:///{db_file.replace(os.sep, '/')}"
        app.config['SQLALCHEMY_DATABASE_URI'] = normalized_uri
        logger.info(f"Using SQLite database at: {db_file}")
    else:
        app.config['SQLALCHEMY_DATABASE_URI'] = db_uri
except Exception as _db_conf_e:
    logger.warning(f"DB URI normalization failed (continuing with provided URI): {_db_conf_e}")
    app.config['SQLALCHEMY_DATABASE_URI'] = db_uri

app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)
if Migrate is not None:
    migrate = Migrate(app, db)
else:
    migrate = None

# --- Lightweight schema bootstrap to ensure new columns exist (for SQLite) ---
def _ensure_schema_bootstrap():
    try:
        with app.app_context():
            # Create tables if not exist
            db.create_all()
            # Add validation_error column to query_logs if missing
            try:
                res = db.session.execute(_sql_text("PRAGMA table_info(query_logs);")).mappings().all()
                cols = {r['name'] for r in res}
                if 'validation_error' not in cols:
                    db.session.execute(_sql_text("ALTER TABLE query_logs ADD COLUMN validation_error TEXT"))
                    db.session.commit()
                    logger.info("Schema bootstrap: added query_logs.validation_error")
                if 'prompt_variant' not in cols:
                    db.session.execute(_sql_text("ALTER TABLE query_logs ADD COLUMN prompt_variant VARCHAR(1)"))
                    db.session.commit()
                    logger.info("Schema bootstrap: added query_logs.prompt_variant")
                if 'model_variant' not in cols:
                    db.session.execute(_sql_text("ALTER TABLE query_logs ADD COLUMN model_variant VARCHAR(20)"))
                    db.session.commit()
                    logger.info("Schema bootstrap: added query_logs.model_variant")
                if 'gate_intent' not in cols:
                    db.session.execute(_sql_text("ALTER TABLE query_logs ADD COLUMN gate_intent VARCHAR(50)"))
                    db.session.commit()
                    logger.info("Schema bootstrap: added query_logs.gate_intent")
                if 'gate_confidence' not in cols:
                    db.session.execute(_sql_text("ALTER TABLE query_logs ADD COLUMN gate_confidence FLOAT"))
                    db.session.commit()
                    logger.info("Schema bootstrap: added query_logs.gate_confidence")
                if 'used_gate' not in cols:
                    db.session.execute(_sql_text("ALTER TABLE query_logs ADD COLUMN used_gate BOOLEAN"))
                    db.session.commit()
                    logger.info("Schema bootstrap: added query_logs.used_gate")
            except Exception as ie:
                logger.warning(f"Schema bootstrap (query_logs.validation_error) skipped: {ie}")
    except Exception as e:
        logger.warning(f"Schema bootstrap failed: {e}")

_ensure_schema_bootstrap()

# Simple in-process counter for self-training
_self_train_state = { 'date': time.strftime('%Y-%m-%d'), 'count': 0 }

def _can_self_train_now():
    try:
        today = time.strftime('%Y-%m-%d')
        if _self_train_state['date'] != today:
            _self_train_state['date'] = today
            _self_train_state['count'] = 0
        return _self_train_state['count'] < SELF_TRAIN_DAILY_CAP
    except Exception:
        return False

def _bump_self_train_count():
    try:
        _self_train_state['count'] += 1
        # Append to CSV log for persistence/analytics
        try:
            data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
            os.makedirs(data_dir, exist_ok=True)
            log_path = os.path.join(data_dir, 'self_train_log.csv')
            ts = time.strftime('%Y-%m-%dT%H:%M:%S')
            with open(log_path, 'a', encoding='utf-8') as f:
                if f.tell() == 0:
                    f.write('timestamp,count\n')
                f.write(f"{ts},{_self_train_state['count']}\n")
        except Exception as e:
            logger.debug(f"self-train CSV log failed: {e}")
    except Exception:
        pass

# Enhanced Models
class Ticket(db.Model):
    __tablename__ = 'tickets'
    
    id = db.Column(db.Integer, primary_key=True)
    ticket_id = db.Column(db.String(20), unique=True, nullable=False)
    machine_id = db.Column(db.String(50), nullable=False)
    problem_type = db.Column(db.String(100), nullable=False)
    severity = db.Column(db.String(20), nullable=False)
    priority = db.Column(db.String(20), default='Medium')
    location = db.Column(db.String(100), nullable=False)
    reported_by = db.Column(db.String(50), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    attachments = db.Column(db.JSON)
    assigned_to = db.Column(db.String(50))
    status = db.Column(db.String(20), default='open')
    resolved_at = db.Column(db.DateTime)
    history = db.Column(db.JSON, default=lambda: [])
    ai_analysis = db.Column(db.JSON)
    visual_guide_url = db.Column(db.String(500))

    def to_dict(self):
        return {
            'ticket_id': self.ticket_id,
            'machine_id': self.machine_id,
            'problem_type': self.problem_type,
            'severity': self.severity,
            'priority': self.priority,
            'location': self.location,
            'reported_by': self.reported_by,
            'timestamp': self.timestamp.isoformat(),
            'attachments': self.attachments or [],
            'assigned_to': self.assigned_to,
            'status': self.status,
            'resolved_at': self.resolved_at.isoformat() if self.resolved_at else None,
            'history': self.history or [],
            'ai_analysis': self.ai_analysis or {},
            'visual_guide_url': self.visual_guide_url
        }

class QueryLog(db.Model):
    __tablename__ = 'query_logs'
    
    id = db.Column(db.Integer, primary_key=True)
    user_input = db.Column(db.Text, nullable=False)
    intent = db.Column(db.String(50))
    confidence = db.Column(db.Float)
    extracted_info = db.Column(db.JSON)
    response_message = db.Column(db.Text)
    ai_model_used = db.Column(db.String(20))  # gemini, deepseek, rule_based
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    needs_review = db.Column(db.Boolean, default=False)
    raw_ai_response = db.Column(db.Text)
    validation_error = db.Column(db.Text)  # may not exist on old DBs; logging handles fallback
    prompt_variant = db.Column(db.String(1))  # 'A' or 'B'
    model_variant = db.Column(db.String(20))  # 'gemini' | 'deepseek' | 'rule_based' | 'intent_gate'
    gate_intent = db.Column(db.String(50))
    gate_confidence = db.Column(db.Float)
    used_gate = db.Column(db.Boolean, default=False)
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_input': self.user_input,
            'intent': self.intent,
            'confidence': self.confidence,
            'extracted_info': self.extracted_info or {},
            'response_message': self.response_message,
            'ai_model_used': self.ai_model_used,
            'timestamp': self.timestamp.isoformat(),
            'needs_review': self.needs_review,
            'raw_ai_response': self.raw_ai_response,
            'validation_error': getattr(self, 'validation_error', None),
            'prompt_variant': getattr(self, 'prompt_variant', None),
            'model_variant': getattr(self, 'model_variant', None),
            'gate_intent': getattr(self, 'gate_intent', None),
            'gate_confidence': getattr(self, 'gate_confidence', None),
            'used_gate': getattr(self, 'used_gate', None)
        }

# Enhanced Data Management
class DataManager:
    def __init__(self):
        self.machines_df = None
        self.techs_df = None
        self.utterances_df = None
        self.load_data()
    
    def load_data(self):
        try:
            machines_csv = os.path.join(DATA_DIR, 'machines.csv')
            techs_csv = os.path.join(DATA_DIR, 'technicians.csv')
            utter_csv = os.path.join(DATA_DIR, 'labeled_utterances.csv')

            # Be tolerant to comments and malformed rows in training CSVs
            self.machines_df = pd.read_csv(machines_csv, encoding='utf-8')
            self.techs_df = pd.read_csv(techs_csv, encoding='utf-8')
            # Use engine='python' and on_bad_lines='skip' to avoid crashing on unquoted commas
            self.utterances_df = pd.read_csv(
                utter_csv,
                encoding='utf-8',
                engine='python',
                on_bad_lines='skip',
                comment='#'
            )
            logger.info("Data loaded successfully")
        except Exception as e:
            logger.warning(f"Data optional load issue (continuing with fallbacks): {e}")
            # Create empty dataframes as fallback
            self.machines_df = pd.DataFrame()
            self.techs_df = pd.DataFrame()
            self.utterances_df = pd.DataFrame()

    def summarize_by_location(self, location: str) -> Dict:
        summary = {
            'location': location,
            'total_machines': 0,
            'machine_names': [],
            'open_tickets': 0,
            'recent_tickets': []
        }
        try:
            # Prefer synthesized cards if raw CSV doesn't have catalog columns
            cards = self.get_machine_cards(limit=100)
            if cards:
                loc_cards = [c for c in cards if str(c.get('location','')).lower().startswith(location.lower())]
                summary['total_machines'] = len(loc_cards)
                summary['machine_names'] = [c.get('name', 'Machine') for c in loc_cards][:5] if loc_cards else []
            else:
                if not self.machines_df.empty and 'location' in self.machines_df.columns:
                    loc_mask = self.machines_df['location'].str.contains(location, case=False, na=False)
                    subset = self.machines_df[loc_mask]
                    summary['total_machines'] = len(subset)
                    if 'name' in subset.columns:
                        summary['machine_names'] = subset['name'].head(5).tolist()

            # Include recent tickets from DB in that location
            recent = Ticket.query.order_by(Ticket.timestamp.desc()).limit(20).all()
            tickets_in_loc = [t.to_dict() for t in recent if (t.location or '').lower().find(location.lower()) != -1]
            summary['open_tickets'] = len([t for t in tickets_in_loc if t['status'] == 'open'])
            summary['recent_tickets'] = [
                f"{t['ticket_id']}: {t['machine_id']} - {t['problem_type']} ({t['status']})" for t in tickets_in_loc[:5]
            ]
        except Exception as e:
            logger.error(f"Summarize error: {e}")
        return summary
    
    def get_machine_list(self) -> str:
        if self.machines_df.empty:
            return "No machines available"
        return ", ".join(self.machines_df['machine_id'] + " (" + self.machines_df['name'] + ")")
    
    def get_tech_list(self) -> str:
        if self.techs_df.empty:
            return "No technicians available"
        return ", ".join(self.techs_df['name'] + " (" + self.techs_df['skills'] + ")")

    def get_machine_cards(self, limit: int = 6) -> List[Dict]:
        """Return machine cards for frontend. If CSV is a sensor time-series (timestamp + sensor_*),
        synthesize cards from the latest rows. Otherwise, pass-through machine catalog if available.
        """
        try:
            if self.machines_df.empty:
                return []
            cols = set(self.machines_df.columns.str.lower())
            is_timeseries = ('timestamp' in cols) and any(c.startswith('sensor_') for c in cols)
            if not is_timeseries and {'machine_id','name','location','line','priority','manufacturer','skills_required'}.issubset(cols):
                # Already in card format
                records = self.machines_df.to_dict('records')
                # Normalize optional fields
                for r in records:
                    if 'status' not in r:
                        r['status'] = r.get('machine_status') or 'NORMAL'
                    if 'timestamp' not in r:
                        r['timestamp'] = None
                return records
            # Synthesize from latest rows
            df_tail = self.machines_df.tail(limit).copy()
            cards = []
            default_skills = ['mechanical','electrical','pneumatic']
            manufacturers = ['PlastTech','ConveyCorp','PackPro','ScanTech','CoolCorp','RoboMax']
            for idx, row in df_tail.reset_index(drop=True).iterrows():
                status = str(row.get('machine_status', 'NORMAL')).upper()
                priority = 'High' if status != 'NORMAL' else 'Medium'
                plant = 'Plant A' if (idx % 2 == 0) else 'Plant B'
                line_num = (idx % 3) + 1
                cards.append({
                    'machine_id': f"Machine-{idx+1}",
                    'name': f"Production Unit {idx+1}",
                    'location': f"{plant} - Line {line_num}",
                    'line': f"Line {line_num}",
                    'priority': priority,
                    'manufacturer': manufacturers[idx % len(manufacturers)],
                    'skills_required': ','.join(default_skills),
                    'status': status,
                    'timestamp': str(row.get('timestamp')) if 'timestamp' in self.machines_df.columns else None
                })
            return cards
        except Exception as e:
            logger.error(f"Machine cards error: {e}")
            return []

    def get_system_summary(self) -> Dict:
        """Lightweight system summary for AI replies and dashboard."""
        try:
            total_tickets = Ticket.query.count()
            open_tickets = Ticket.query.filter_by(status='open').count()
        except Exception:
            total_tickets = 0
            open_tickets = 0
        machines_count = 0 if self.machines_df.empty else len(self.machines_df)
        latest_ts = None
        try:
            if not self.machines_df.empty and 'timestamp' in self.machines_df.columns:
                latest_ts = str(self.machines_df['timestamp'].iloc[-1])
        except Exception:
            latest_ts = None
        return {
            'total_machines_rows': machines_count,
            'latest_sensor_timestamp': latest_ts,
            'total_tickets': total_tickets,
            'open_tickets': open_tickets
        }
    
    def get_few_shot_examples(self, count: int = 15) -> str:
        if self.utterances_df.empty:
            return "No training examples available"
        
        # Include diverse examples: normal, typos, nonsense
        examples = []
        
        # Add regular examples
        regular_examples = self.utterances_df.sample(min(count-5, len(self.utterances_df)))
        for _, ex in regular_examples.iterrows():
            examples.append(f"User: {ex['utterance']}\nIntent: {ex['intent']}\nEntities: machine_id={ex.get('machine_id','')}, problem_type={ex.get('problem_type','')}, severity={ex.get('severity','')}, location={ex.get('location','')}\nResponse: Understood! I'll help you with that.")
        
        # Add typo/nonsense examples for better handling
        typo_examples = [
            "User: machin 5 is overhating\nIntent: report_issue\nEntities: machine_id=Machine-5, problem_type=overheating, severity=high, location=Plant A\nResponse: I understand Machine 5 is overheating. Let me create a ticket for that.",
            "User: hey\nIntent: greeting\nEntities: \nResponse: Hello! How can I help you with maintenance today?",
            "User: random text\nIntent: unknown\nEntities: \nResponse: I didn't quite catch that. Could you tell me about a machine issue or what you need help with?",
            "User: give me all report\nIntent: query_data\nEntities: \nResponse: I'll get you the maintenance reports and data summary.",
            "User: status?\nIntent: query_status\nEntities: \nResponse: Let me check the current ticket status for you."
        ]
        examples.extend(typo_examples)
        
        return '\n\n'.join(examples)

def _append_labeled_utterance(utterance: str, intent: str, extracted: Dict):
    """Append a single labeled example to data/labeled_utterances.csv and reload data.
    Columns: utterance,intent,machine_id,problem_type,severity,location,timestamp
    """
    try:
        csv_path = os.path.join(DATA_DIR, 'labeled_utterances.csv')
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
        row = {
            'utterance': utterance,
            'intent': intent,
            'machine_id': (extracted or {}).get('machine_id') or '',
            'problem_type': (extracted or {}).get('problem_type') or '',
            'severity': (extracted or {}).get('severity') or '',
            'location': (extracted or {}).get('location') or '',
            'timestamp': datetime.utcnow().isoformat()
        }
        with open(csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(
                f,
                fieldnames=['utterance','intent','machine_id','problem_type','severity','location','timestamp']
            )
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
        # After append, refresh in-memory data so future answers can leverage it
        try:
            data_manager.load_data()
        except Exception as _:
            pass
    except Exception as e:
        logger.warning(f"Failed to append labeled utterance: {e}")

# Advanced NLU Engine
class AdvancedNLUEngine:
    def __init__(self, data_manager: DataManager):
        self.data_manager = data_manager
        self._gate = None  # lazy-loaded

    def _load_intent_gate(self):
        if self._gate is not None:
            return self._gate

    def online_update_gate(self, utterance: str, intent: str) -> bool:
        """Online update the intent gate with a single labeled example if supported."""
        gate = self._load_intent_gate()
        if not gate:
            return False
        try:
            vec = gate['vectorizer']
            clf = gate['clf']
            labels = gate.get('labels') or getattr(clf, 'classes_', None)
            if not hasattr(clf, 'partial_fit') or labels is None:
                return False
            X = vec.transform([utterance])
            clf.partial_fit(X, [intent], classes=labels)
            # Persist update
            joblib.dump({'vectorizer': vec, 'clf': clf, 'labels': list(labels)}, GATE_MODEL_PATH)
            logger.info("Online updated intent gate with new label '%s'", intent)
            return True
        except Exception as e:
            logger.warning(f"Online update failed: {e}")
            return False
        try:
            model = joblib.load(GATE_MODEL_PATH)
            self._gate = model  # expects dict with keys: vectorizer, clf, labels
            logger.info("Intent gate loaded from %s", GATE_MODEL_PATH)
        except Exception as e:
            logger.warning(f"Intent gate not available: {e}")
            self._gate = None
        return self._gate
        
    def create_optimized_prompt(self, user_input: str, recent_tickets: List[Dict], prompt_variant: str = 'A') -> str:
        machine_list = self.data_manager.get_machine_list()
        tech_list = self.data_manager.get_tech_list()
        few_shot_examples = self.data_manager.get_few_shot_examples()
        tickets_summary = "\n".join([
            f"Ticket {t['ticket_id']}: {t['machine_id']} - {t['problem_type']} (Status: {t['status']})"
            for t in recent_tickets
        ]) if recent_tickets else "No recent tickets"

        return f"""
You are an expert AI Maintenance Assistant. Parse the user's message, infer intent/entities, and produce ONLY strict JSON per schema. No markdown, no code fences, no extra text.

CONTEXT:
- Available Machines: {machine_list}
- Available Technicians: {tech_list}
- Recent Tickets: {tickets_summary}

FEW-SHOT EXAMPLES (style and coverage hints):
{few_shot_examples}

JSON SCHEMA (return exactly these fields):
{{
  "intent": "greeting|report_issue|query_data|query_status|help|system_status|unknown",
  "confidence": 0.0-1.0,
  "extracted_info": {{
    "machine_id": "Machine-# or empty",
    "problem_type": "canonical issue type or empty",
    "severity": "critical|high|medium|low or empty",
    "location": "Plant A|Plant B|detected|empty"
  }},
  "response_message": "Natural, concise, helpful response"
}}

OUTPUT RULES:
- Output ONLY JSON, no commentary.
- If unsure, set intent to "unknown" and confidence <= 0.5.
- Be robust to typos and partial info.
- Prefer known machines/locations when clearly implied.
 - Briefly think step-by-step INTERNALLY (no chain-of-thought in output) for up to ~10 seconds before answering.
 - The "response_message" must sound natural and human (concise, friendly, professional).
 - Tone: ChatGPT-like — clear, friendly, concise; use first-person and contractions where natural; avoid over-formality and boilerplate; suggest a brief next step or ask one clarifying question if needed.
 - Default tone: friendly.
  - Prompt Variant: {prompt_variant}

User message: "{user_input}"
"""

    def call_gemini(self, prompt: str) -> Optional[Dict]:
        try:
            # Lazy import to avoid requiring google/genai deps when not used
            import google.generativeai as genai
            genai.configure(api_key=GEMINI_API_KEY)
            _g_model = genai.GenerativeModel('gemini-pro')
            response = _g_model.generate_content(prompt)
            logger.info(f"Gemini response: {response.text}")
            
            # Extract JSON from response
            json_match = _re.search(r'\{.*\}', response.text, _re.DOTALL)
            if json_match:
                return json.loads(json_match.group(0))
            return None
        except Exception as e:
            logger.error(f"Gemini error: {e}")
            return None

    def call_deepseek(self, prompt: str) -> Optional[Dict]:
        try:
            print(f"[DEBUG] Calling DeepSeek API...")
            headers = {
                'Authorization': f'Bearer {DEEPSEEK_API_KEY}',
                'Content-Type': 'application/json'
            }
            
            # Extract the raw user message from the composite prompt
            try:
                m = _re.search(r'User message:\s*"(.*?)"', prompt, _re.DOTALL)
                user_msg = m.group(1) if m else prompt
            except Exception:
                user_msg = prompt

            # Concise, schema-driven instruction to improve JSON reliability
            simple_prompt = f"""
You are an AI Maintenance Assistant. Analyze the user message, BRIEFLY think internally for up to ~10 seconds, and return ONLY strict JSON (no markdown, no extra text) with:
{{
  "intent": "greeting|report_issue|query_data|query_status|help|system_status|unknown",
  "confidence": 0.0-1.0,
  "extracted_info": {{
    "machine_id": "Machine-# or empty",
    "problem_type": "canonical issue type or empty",
    "severity": "critical|high|medium|low or empty",
    "location": "Plant A|Plant B|detected|empty"
  }},
  "response_message": "Natural, concise, helpful response"
}}

User message: "{user_msg}"
"""
            
            payload = {
                "model": "deepseek-chat",
                "messages": [
                    {"role": "user", "content": simple_prompt}
                ],
                "temperature": 0.1,
                "max_tokens": 350
            }
            
            print(f"[DEBUG] DeepSeek payload: {json.dumps(payload, indent=2)}")
            
            response = requests.post(
                'https://api.deepseek.com/v1/chat/completions',
                headers=headers,
                json=payload,
                timeout=15
            )
            
            print(f"[DEBUG] DeepSeek status code: {response.status_code}")
            print(f"[DEBUG] DeepSeek raw response: {response.text}")
            
            if response.status_code == 200:
                response_data = response.json()
                content = response_data['choices'][0]['message']['content']
                logger.info(f"DeepSeek response: {content}")
                
                # Extract JSON from response
                json_match = _re.search(r'\{.*\}', content, _re.DOTALL)
                if json_match:
                    result = json.loads(json_match.group(0))
                    print(f"[DEBUG] DeepSeek parsed result: {result}")
                    return result
            else:
                print(f"[ERROR] DeepSeek API failed: {response.status_code} - {response.text}")
            return None
        except Exception as e:
            print(f"[ERROR] DeepSeek exception: {e}")
            logger.error(f"DeepSeek error: {e}")
            return None

    def rule_based_fallback(self, user_input: str) -> Dict:
        """Enhanced rule-based NLU with fuzzy matching and context awareness"""
        user_input_lower = user_input.lower()
        # Normalize common typos and variants
        normalization_map = {
            ' plan a': ' plant a',
            ' plan b': ' plant b',
            ' plnt ': ' plant ',
            ' ln ': ' line ',
        }
        for k, v in normalization_map.items():
            user_input_lower = user_input_lower.replace(k, v)

        extracted_info = {}
        intent = 'unknown'
        confidence = 0.3

        # Explicit plant/line detection
        plant_match = _re.search(r"\bplant\s*([ab])\b", user_input_lower)
        if plant_match:
            plant_letter = plant_match.group(1).upper()
            extracted_info['location'] = f"Plant {plant_letter}"
            # If message is simply a plant mention, treat as data query
            if user_input_lower.strip() in [f"plant {plant_letter.lower()}", f"plant {plant_letter}"]:
                intent = 'query_data'
                confidence = max(confidence, 0.7)

        # Machine detection with fuzzy matching
        machines = self.data_manager.machines_df['machine_id'].tolist() if not self.data_manager.machines_df.empty else []
        machine_patterns = [r'machine\s*(\d+)', r'machine\s*#(\d+)', r'm\s*(\d+)', r'(\d+)\s*machine']
        
        found_machine = None
        for pattern in machine_patterns:
            match = _re.search(pattern, user_input_lower, _re.IGNORECASE)
            if match:
                found_machine = f"Machine-{match.group(1)}"
                break
        
        if not found_machine and machines:
            close_matches = difflib.get_close_matches(user_input_lower, [m.lower() for m in machines], n=1, cutoff=0.6)
            if close_matches:
                found_machine = machines[[m.lower() for m in machines].index(close_matches[0])]
        
        if found_machine:
            extracted_info['machine_id'] = found_machine

        # Problem type detection
        problem_keywords = {
            'overheating': ['overheating', 'overhating', 'hot', 'heat', 'temperature', 'burning', 'smoking'],
            'leaking': ['leaking', 'leak', 'drip', 'water', 'fluid', 'oil', 'liquid'],
            'vibration': ['vibration', 'vibrating', 'shake', 'shaking', 'trembling'],
            'noise': ['noise', 'loud', 'sound', 'clanking', 'grinding', 'screeching'],
            'jammed': ['jammed', 'stuck', 'blocked', 'clogged', 'obstructed'],
            'broken': ['broken', 'damaged', 'faulty', 'not working', 'defective'],
            'electrical': ['electrical', 'power', 'voltage', 'current', 'spark'],
            'mechanical': ['mechanical', 'gear', 'bearing', 'pulley', 'belt']
        }

        for problem_type, keywords in problem_keywords.items():
            if any(keyword in user_input_lower for keyword in keywords):
                extracted_info['problem_type'] = problem_type
                break

        # Manufacturer detection (e.g., ConveyCorp)
        try:
            manufacturers = [] if self.data_manager.machines_df.empty else [
                str(m).lower() for m in self.data_manager.machines_df['manufacturer'].unique()
            ]
            for mfr in manufacturers:
                if mfr and mfr in user_input_lower:
                    extracted_info['manufacturer'] = mfr
                    # If user mentions only a manufacturer, assume data query
                    if intent == 'unknown':
                        intent = 'query_data'
                        confidence = max(confidence, 0.6)
                    break
        except Exception:
            pass

        # Intent detection (improved)
        intent_keywords = {
            'report_issue': ['report', 'issue', 'problem', 'broken', 'fault', 'error', 'trouble', 'malfunction', 'not working', 'stopped', 'failed', 'leak', 'overheating', 'jammed', 'vibration', 'noise', 'smoking'],
            'query_data': ['data', 'information', 'list', 'show', 'tell me', 'what', 'how many', 'overall', 'report', 'summary', 'analytics', 'insights', 'all report', 'structure', 'schema', 'happening in'],
            'query_status': ['status', 'ticket', 'update', 'progress', 'assigned', 'technician', 'eta', 'when', 'who'],
            'help': ['help', 'assist', 'support', 'guide', 'how to', 'what should', 'advice'],
            'greeting': ['hello', 'hi', 'hey', 'good morning', 'good afternoon', 'good evening', 'yo', 'sup', 'howdy', 'hola', 'greetings'],
            'system_status': ['how are you', 'are you online', 'system status', 'are you working']
        }
        
        # Special case: if input is very short and common, treat as greeting
        if len(user_input.strip()) <= 3 and user_input_lower in ['hey', 'hi', 'yo', 'sup']:
            intent = 'greeting'
            confidence = 0.9
        elif user_input_lower.strip() in ['hello', 'hi there', 'hey there']:
            intent = 'greeting'
            confidence = 0.95

        # Heuristics: if text asks for report/summary/list and mentions a plant/location, prefer query_data
        if any(k in user_input_lower for k in ['report of', 'give me report', 'summary of', 'show report', 'list all', 'give all', 'list machines']) and ('plant a' in user_input_lower or 'plant b' in user_input_lower or 'plant' in user_input_lower or 'location' in user_input_lower):
            intent = 'query_data'
            confidence = max(confidence, 0.8)

        # Only update if not already set by special cases
        if intent == 'unknown':
            max_confidence = 0
            detected_intent = 'unknown'
            
            for intent_type, keywords in intent_keywords.items():
                matches = sum(1 for keyword in keywords if keyword in user_input_lower)
                if matches > 0:
                    current_confidence = min(0.95, 0.3 + (matches * 0.15))
                    if current_confidence > max_confidence:
                        max_confidence = current_confidence
                        detected_intent = intent_type

            intent = detected_intent
            confidence = max_confidence

        # Generate human-like responses
        response_templates = {
            'report_issue': [
                "Got it! I'll create a maintenance ticket for this issue and assign a technician.",
                "Thanks for reporting this. I'm logging the issue and will get someone on it right away.",
                "I understand there's a problem. Let me create a ticket and notify the maintenance team."
            ],
            'query_data': [
                "I'll pull up the maintenance data and reports for you.",
                "Let me get you the latest information from our system.",
                "Sure! I'll gather the maintenance reports and data you need.",
                "Here's what I can share. If you specify a plant, line, machine, or manufacturer, I can narrow it down.",
                "I can summarize by Plant A or Plant B, or even by line or machine if you tell me which."
            ],
            'query_status': [
                "I'll check the current status of your tickets.",
                "Let me look up the progress on your maintenance requests.",
                "I'll find out who's assigned and what the current status is."
            ],
            'help': [
                "I'm here to help! You can report equipment issues, check ticket status, or get maintenance data.",
                "Happy to assist! I can help you with reporting problems, checking updates, or getting system information.",
                "I'm your maintenance assistant. Ask me about machine issues, ticket status, or data reports."
            ],
            'greeting': [
                "Hello! How can I help you with maintenance today?",
                "Hi there! What can I assist you with?",
                "Hey! Need help with any equipment or maintenance issues?"
            ],
            'system_status': [
                "I'm online and running smoothly! How can I help?",
                "All systems look good on my end. What do you need?",
                "I'm up and ready. Tell me what you'd like to check."
            ],
            'unknown': [
                "I didn't quite catch that. Could you tell me about a machine issue or what you need help with?",
                "I'm not sure I understood. You can report equipment problems, check ticket status, or ask for maintenance data.",
                "Could you rephrase that? I'm here to help with maintenance issues and information."
            ]
        }

        # Dynamic, context-aware responses
        response_message = None

        # Structure/schema request
        if any(x in user_input_lower for x in ['structure', 'schema', 'data structure']):
            response_message = (
                "Here’s our ticket structure: ticket_id, machine_id, problem_type, severity (low/medium/high/critical), "
                "location, reported_by, timestamp, attachments, assigned_to, status (open/in_progress/closed), history. "
                "Tell me what you’d like to see and I’ll fetch it."
            )

        # Plant/location summary for query_data
        if not response_message and intent == 'query_data':
            try:
                loc = extracted_info.get('location')
                if not loc:
                    if 'plant a' in user_input_lower:
                        loc = 'Plant A'
                    elif 'plant b' in user_input_lower:
                        loc = 'Plant B'
                    elif 'plant c' in user_input_lower:
                        loc = 'Plant C'
                if loc:
                    summary = self.data_manager.summarize_by_location(loc)
                    names = ", ".join(summary['machine_names']) if summary['machine_names'] else '—'
                    recent = "<br>• " + "<br>• ".join(summary['recent_tickets']) if summary['recent_tickets'] else ' None'
                    # If user asked to list machines/IDs, show a concise list
                    if any(k in user_input_lower for k in ['list machines', 'give all machine', 'machine id']):
                        list_html = ', '.join(summary['machine_names']) if summary['machine_names'] else '—'
                        response_message = (
                            f"Machines at <b>{summary['location']}</b>:<br>"
                            f"{list_html}"
                        )
                    else:
                        response_message = (
                            f"Here’s what’s happening in <b>{summary['location']}</b>:<br>"
                            f"• Machines: <b>{summary['total_machines']}</b><br>"
                            f"• Open tickets: <b>{summary['open_tickets']}</b><br>"
                            f"• Top machines: {names}<br>"
                            f"• Recent tickets:{recent}"
                        )
            except Exception as _:
                pass

        # System status snapshot
        if not response_message and intent == 'system_status':
            try:
                a = self.data_manager.summarize_by_location('Plant A')
                b = self.data_manager.summarize_by_location('Plant B')
                response_message = (
                    "I’m online and everything looks healthy. Quick snapshot:<br>"
                    f"• Plant A — Machines: <b>{a['total_machines']}</b>, Open tickets: <b>{a['open_tickets']}</b><br>"
                    f"• Plant B — Machines: <b>{b['total_machines']}</b>, Open tickets: <b>{b['open_tickets']}</b><br>"
                    "What would you like to check next?"
                )
            except Exception as _:
                pass

        if not response_message:
            response_message = random.choice(response_templates.get(intent, response_templates['unknown']))

        return {
            'intent': intent,
            'confidence': confidence,
            'extracted_info': extracted_info,
            'response_message': response_message,
            'ai_model_used': 'rule_based'
        }

    def process_query(self, user_input: str, recent_tickets: List[Dict] = None, prompt_variant: str = 'A', provider_override: Optional[str] = None, use_gate: bool = True, gate_threshold: Optional[float] = None) -> Dict:
        """Main NLU processing with AI fallback chain"""
        if recent_tickets is None:
            recent_tickets = []

        prompt = self.create_optimized_prompt(user_input, recent_tickets, prompt_variant=prompt_variant)
        result = None
        ai_model_used = None
        raw_ai_response = None

        # Decide provider (override > env)
        provider = (provider_override or AI_PROVIDER or 'none').lower()

        # Try local intent gate first (to reduce cost/latency)
        used_gate = False
        gate_pred = None
        gate_conf = None
        if use_gate:
            gate = self._load_intent_gate()
            if gate:
                try:
                    vec = gate['vectorizer']
                    clf = gate['clf']
                    labels = gate['labels']
                    X = vec.transform([user_input])
                    if hasattr(clf, 'predict_proba'):
                        proba = clf.predict_proba(X)[0]
                    else:
                        import numpy as np
                        z = clf.decision_function(X)
                        z = z if isinstance(z, (list, tuple)) or hasattr(z, 'shape') else [z]
                        z = np.array(z).reshape(-1)
                        # softmax
                        e = np.exp(z - np.max(z))
                        proba = (e / e.sum())
                    idx = int(proba.argmax())
                    gate_pred = labels[idx]
                    gate_conf = float(proba[idx])
                    thr = gate_threshold if gate_threshold is not None else DEFAULT_GATE_THRESHOLD
                    easy_intents = {"greeting", "help", "query_status", "system_status"}
                    if gate_conf >= thr and gate_pred in easy_intents:
                        used_gate = True
                        # Produce a lightweight response; entities empty
                        result = {
                            'intent': gate_pred,
                            'confidence': gate_conf,
                            'extracted_info': {},
                            'response_message': self.humanize_message(self._craft_simple_response(gate_pred, user_input))
                        }
                        result['user_input'] = user_input
                        result['ai_model_used'] = 'intent_gate'
                        result['raw_ai_response'] = None
                        result['prompt_variant'] = prompt_variant
                        result['model_variant'] = 'intent_gate'
                        result['needs_review'] = result['confidence'] < 0.5
                        result['gate_intent'] = gate_pred
                        result['gate_confidence'] = gate_conf
                        result['used_gate'] = True
                        # Optional self-train from confident self-labels is moot here (already gate path)
                        return result
                except Exception as e:
                    logger.warning(f"Intent gate inference failed: {e}")

        # Try external providers based on config
        if provider == 'gemini':
            validation_error = None
            ai_result = self.call_gemini(prompt)
            if ai_result:
                ok, err = self.validate_ai_response_details(ai_result)
                if ok:
                    result = ai_result
                    ai_model_used = 'gemini'
                    raw_ai_response = str(ai_result)
                else:
                    validation_error = f"gemini_invalid_first: {err}"
                    # Retry once
                    ai_result_retry = self.call_gemini(prompt)
                    if ai_result_retry:
                        ok2, err2 = self.validate_ai_response_details(ai_result_retry)
                        if ok2:
                            result = ai_result_retry
                            ai_model_used = 'gemini'
                            raw_ai_response = str(ai_result_retry)
                        else:
                            validation_error += f"; retry_invalid: {err2}"
            if validation_error:
                # attach for logging later
                if result is None:
                    result = {}
                result['validation_error'] = validation_error
        elif provider == 'deepseek':
            validation_error = None
            ai_result = self.call_deepseek(prompt)
            if ai_result:
                ok, err = self.validate_ai_response_details(ai_result)
                if ok:
                    result = ai_result
                    ai_model_used = 'deepseek'
                    raw_ai_response = str(ai_result)
                else:
                    validation_error = f"deepseek_invalid_first: {err}"
                    # Retry once
                    ai_result_retry = self.call_deepseek(prompt)
                    if ai_result_retry:
                        ok2, err2 = self.validate_ai_response_details(ai_result_retry)
                        if ok2:
                            result = ai_result_retry
                            ai_model_used = 'deepseek'
                            raw_ai_response = str(ai_result_retry)
                        else:
                            validation_error += f"; retry_invalid: {err2}"
            if validation_error:
                if result is None:
                    result = {}
                result['validation_error'] = validation_error
        elif provider == 'spacy':
            ai_result = self.call_spacy(user_input)
            if ai_result:
                ok, err = self.validate_ai_response_details(ai_result)
                if ok:
                    result = ai_result
                    ai_model_used = 'spacy'
                    raw_ai_response = str(ai_result)
        elif provider == 'nltk':
            ai_result = self.call_nltk(user_input)
            if ai_result:
                ok, err = self.validate_ai_response_details(ai_result)
                if ok:
                    result = ai_result
                    ai_model_used = 'nltk'
                    raw_ai_response = str(ai_result)
        elif provider == 'rasa':
            ai_result = self.call_rasa(user_input)
            if ai_result:
                ok, err = self.validate_ai_response_details(ai_result)
                if ok:
                    result = ai_result
                    ai_model_used = 'rasa'
                    raw_ai_response = str(ai_result)
        elif provider == 'dialogflow':
            ai_result = self.call_dialogflow(user_input)
            if ai_result:
                ok, err = self.validate_ai_response_details(ai_result)
                if ok:
                    result = ai_result
                    ai_model_used = 'dialogflow'
                    raw_ai_response = str(ai_result)

        # Fallback to rule-based
        if not result:
            result = self.rule_based_fallback(user_input)
            ai_model_used = result.pop('ai_model_used', 'rule_based')

        # Ensure all required fields
        result.setdefault('intent', 'unknown')
        result.setdefault('confidence', 0.0)
        result.setdefault('extracted_info', {})
        result.setdefault('response_message', "I'm here to help with maintenance. What do you need?")
        result['user_input'] = user_input
        result['ai_model_used'] = ai_model_used
        result['raw_ai_response'] = raw_ai_response
        result['prompt_variant'] = prompt_variant
        result['model_variant'] = ai_model_used or 'rule_based'
        result['gate_intent'] = gate_pred
        result['gate_confidence'] = gate_conf
        result['used_gate'] = used_gate

        # Optional: self-train the gate using its own confident predictions for easy intents
        try:
            if AUTO_GATE_SELF_TRAIN and used_gate and (result.get('confidence') or 0.0) >= SELF_TRAIN_THRESHOLD and _can_self_train_now():
                if self.online_update_gate(user_input, result.get('intent')):
                    _bump_self_train_count()
        except Exception as e:
            logger.warning(f"Self-train attempt failed: {e}")

        # Flag for review if confidence is low
        result['needs_review'] = result['confidence'] < 0.5

        # Final tone polish (ChatGPT-like): friendly, concise, suggest next step if helpful
        try:
            result['response_message'] = self.humanize_message(
                result.get('response_message', ''),
                result.get('intent', 'unknown'),
                float(result.get('confidence') or 0.0),
                tone='friendly'
            )
        except Exception:
            pass

        return result

    def validate_ai_response(self, response: Dict) -> bool:
        """Validate AI response has required fields"""
        required_fields = ['intent', 'confidence', 'extracted_info', 'response_message']
        return all(field in response for field in required_fields)

    def validate_ai_response_details(self, response: Dict) -> Tuple[bool, str]:
        """Detailed validation returning (ok, error_message)."""
        try:
            missing = [f for f in ['intent', 'confidence', 'extracted_info', 'response_message'] if f not in response]
            if missing:
                return False, f"missing_fields={missing}"
            if not isinstance(response['intent'], str):
                return False, "intent_not_str"
            try:
                conf = float(response['confidence'])
            except Exception:
                return False, "confidence_not_number"
            if not (0.0 <= conf <= 1.0):
                return False, "confidence_out_of_range"
            if not isinstance(response['extracted_info'], dict):
                return False, "extracted_info_not_object"
            if not isinstance(response['response_message'], str):
                return False, "response_message_not_str"
            return True, ""
        except Exception as e:
            return False, f"validation_exception={e}"

    def humanize_message(self, msg: str, intent: str, confidence: float, tone: str = 'default') -> str:
        """Lightweight post-processor to make responses feel closer to ChatGPT: clear, friendly, concise.
        Avoids adding chain-of-thought or excessive verbosity."""
        try:
            text = (msg or '').strip()
            if not text:
                text = "I’m here to help with maintenance. What do you need?"

            # Gentle contractions and tone tweaks
            replacements = {
                "I will": "I'll",
                "I am": "I'm",
                "do not": "don't",
                "cannot": "can't",
                "we will": "we'll",
                "we are": "we're",
            }
            for k, v in replacements.items():
                text = _re.sub(rf"\b{k}\b", v, text, flags=_re.IGNORECASE)

            # Friendly tone softeners
            if tone == 'friendly':
                softeners = [
                    (r"\bplease\b", "please"),
                ]
                # Add a soft opening if the text is too abrupt
                if intent == 'greeting' and not text.lower().startswith(("hi", "hello", "hey")):
                    text = "Hi! " + text
                # Ensure warmth without verbosity
                if intent in ['report_issue', 'query_status', 'query_data'] and not text.endswith(('!', '.')):
                    text += '.'

            # Trim overly long lines
            if len(text) > 320:
                text = text[:317].rstrip() + '...'

            # Suggest a brief next step or clarifier when useful
            follow_up = ''
            if intent in ['unknown', 'help'] or confidence < 0.5:
                follow_up = " Could you share the plant (e.g., Plant A) and machine (e.g., Machine-12)?"
            elif intent == 'report_issue' and ('ticket' not in text.lower()):
                follow_up = " I’ll log a ticket now—does that sound good?"
            elif intent == 'query_data' and ('plant' not in text.lower() and 'system snapshot' in text.lower()):
                follow_up = " If you specify Plant A or Plant B, I can narrow it down."

            text = (text + follow_up).strip()
            return text
        except Exception:
            return msg or "I’m here to help with maintenance. What do you need?"

    def call_spacy(self, user_input: str) -> Optional[Dict]:
        """Lightweight spaCy-based parser. Requires en_core_web_sm model."""
        try:
            if _spacy is None:
                return None
            try:
                nlp = _spacy.load('en_core_web_sm')
            except Exception:
                # Model not present
                logger.warning("spaCy model en_core_web_sm not installed")
                return None
            doc = nlp(user_input)
            # naive heuristics for mapping to schema
            ents = {e.label_: e.text for e in doc.ents}
            extracted = {}
            if 'ORG' in ents:
                extracted['manufacturer'] = ents['ORG']
            if 'GPE' in ents or 'LOC' in ents:
                extracted['location'] = ents.get('GPE') or ents.get('LOC')
            # basic problem detection via nouns/adjectives
            tokens_lower = [t.lemma_.lower() for t in doc if not t.is_stop]
            if any(w in tokens_lower for w in ['overheat','hot','smoke','burn']):
                extracted['problem_type'] = 'overheating'
            if any(w in tokens_lower for w in ['leak','drip','oil','water']):
                extracted['problem_type'] = 'leaking'
            intent = 'report_issue' if any(k in tokens_lower for k in ['issue','problem','broken','fault','error']) or 'problem_type' in extracted else 'unknown'
            confidence = 0.6 if intent != 'unknown' else 0.3
            return {
                'intent': intent,
                'confidence': confidence,
                'extracted_info': extracted,
                'response_message': self.humanize_message(self._craft_simple_response(intent, user_input))
            }
        except Exception as e:
            logger.warning(f"spaCy error: {e}")
            return None

    def call_nltk(self, user_input: str) -> Optional[Dict]:
        """NLTK-based simple parser. Downloads punkt if missing."""
        try:
            if _nltk is None:
                return None
            try:
                # Ensure tokenizer
                _nltk.data.find('tokenizers/punkt')
            except Exception:
                try:
                    _nltk.download('punkt', quiet=True)
                except Exception:
                    pass
            try:
                _nltk.data.find('taggers/averaged_perceptron_tagger')
            except Exception:
                try:
                    _nltk.download('averaged_perceptron_tagger', quiet=True)
                except Exception:
                    pass
            tokens = _nltk_word_tokenize(user_input.lower()) if _nltk_word_tokenize else user_input.lower().split()
            extracted = {}
            # Simple patterning
            if 'plant' in tokens:
                try:
                    idx = tokens.index('plant')
                    if idx + 1 < len(tokens):
                        nxt = tokens[idx+1].strip('ab').upper() if tokens[idx+1] in ['a','b'] else tokens[idx+1]
                        extracted['location'] = f"Plant {nxt}" if nxt in ['A','B'] else f"Plant {tokens[idx+1]}"
                except Exception:
                    pass
            # machine number
            for i, tok in enumerate(tokens):
                if tok.isdigit() and i>0 and tokens[i-1] in ['machine','m']:
                    extracted['machine_id'] = f"Machine-{tok}"
                    break
            # problem keywords
            if any(k in tokens for k in ['overheating','overheat','hot','smoke','burn']):
                extracted['problem_type'] = 'overheating'
            elif any(k in tokens for k in ['leak','leaking','drip','oil','water']):
                extracted['problem_type'] = 'leaking'
            intent = 'report_issue' if 'problem_type' in extracted or any(k in tokens for k in ['problem','issue','broken','fault','error']) else 'unknown'
            confidence = 0.55 if intent != 'unknown' else 0.3
            return {
                'intent': intent,
                'confidence': confidence,
                'extracted_info': extracted,
                'response_message': self.humanize_message(self._craft_simple_response(intent, user_input))
            }
        except Exception as e:
            logger.warning(f"NLTK error: {e}")
            return None

    def call_rasa(self, user_input: str) -> Optional[Dict]:
        """Call a running Rasa NLU server (HTTP API). Set RASA_NLU_URL env."""
        try:
            if not RASA_NLU_URL:
                return None
            resp = requests.post(f"{RASA_NLU_URL.rstrip('/')}/model/parse", json={'text': user_input}, timeout=10)
            if resp.status_code != 200:
                return None
            data = resp.json()
            intent = (data.get('intent') or {}).get('name') or 'unknown'
            confidence = float((data.get('intent') or {}).get('confidence') or 0.0)
            ents = data.get('entities') or []
            extracted = {}
            for e in ents:
                if e.get('entity') in ['machine','machine_id']:
                    extracted['machine_id'] = e.get('value')
                if e.get('entity') in ['location','plant']:
                    extracted['location'] = e.get('value')
                if e.get('entity') in ['problem','issue','problem_type']:
                    extracted['problem_type'] = e.get('value')
            return {
                'intent': intent,
                'confidence': confidence,
                'extracted_info': extracted,
                'response_message': self.humanize_message(self._craft_simple_response(intent, user_input))
            }
        except Exception as e:
            logger.warning(f"Rasa error: {e}")
            return None

    def call_dialogflow(self, user_input: str) -> Optional[Dict]:
        """Call Dialogflow CX/ES via google-cloud-dialogflow (ES style). Requires GOOGLE_APPLICATION_CREDENTIALS.
        Uses DIALOGFLOW_PROJECT_ID and DIALOGFLOW_LANGUAGE_CODE.
        """
        try:
            if _dialogflow is None or not DIALOGFLOW_PROJECT_ID:
                return None
            session_client = _dialogflow.SessionsClient()
            session = session_client.session_path(DIALOGFLOW_PROJECT_ID, 'maintenance-bot-session')
            text_input = _dialogflow.TextInput(text=user_input, language_code=DIALOGFLOW_LANGUAGE_CODE)
            query_input = _dialogflow.QueryInput(text=text_input)
            response = session_client.detect_intent(request={'session': session, 'query_input': query_input})
            query_result = response.query_result
            intent = query_result.intent.display_name if query_result.intent else 'unknown'
            confidence = float(query_result.intent_detection_confidence or 0.0)
            extracted = {}
            params = dict(query_result.parameters) if query_result.parameters else {}
            # Try common fields
            for k, v in params.items():
                if k in ['machine','machine_id']:
                    extracted['machine_id'] = str(v)
                if k in ['location','plant']:
                    extracted['location'] = str(v)
                if k in ['problem','issue','problem_type']:
                    extracted['problem_type'] = str(v)
            return {
                'intent': intent or 'unknown',
                'confidence': confidence,
                'extracted_info': extracted,
                'response_message': self.humanize_message(self._craft_simple_response(intent or 'unknown', user_input))
            }
        except Exception as e:
            logger.warning(f"Dialogflow error: {e}")
            return None

# Initialize components
data_manager = DataManager()
nlu_engine = AdvancedNLUEngine(data_manager)

# Enhanced Assignment Engine
class AIAssignmentEngine:
    def __init__(self, data_manager: DataManager):
        self.data_manager = data_manager
    
    def assign_technician(self, machine_id: str, problem_type: str, severity: str, location: str, ai_analysis: Dict = None) -> Optional[str]:
        """AI-enhanced technician assignment"""
        try:
            if self.data_manager.techs_df.empty or self.data_manager.machines_df.empty:
                return "tech_auto"
            
            # Get machine requirements
            machine_data = self.data_manager.machines_df[self.data_manager.machines_df['machine_id'] == machine_id]
            if machine_data.empty:
                return "tech_auto"
            
            required_skills = machine_data.iloc[0]['skills_required'].split(',')
            
            # Score technicians
            best_tech = None
            best_score = -1
            
            for _, tech in self.data_manager.techs_df.iterrows():
                if tech['status'] != 'available':
                    continue
                
                # Calculate score
                tech_skills = tech['skills'].split(',')
                skill_match = len(set(required_skills) & set(tech_skills))
                availability_score = tech['max_load'] - tech['current_load']
                location_match = 2 if tech['location'] in location else 0
                
                # AI-enhanced scoring
                ai_bonus = 0
                if ai_analysis:
                    complexity = ai_analysis.get('complexity_level', 'moderate')
                    urgency = ai_analysis.get('urgency_score', 5)
                    
                    if complexity == 'complex' and skill_match >= 2:
                        ai_bonus += 3
                    if urgency >= 8 and availability_score >= 3:
                        ai_bonus += 2
                
                total_score = skill_match * 10 + availability_score * 2 + location_match + ai_bonus
                
                if total_score > best_score:
                    best_score = total_score
                    best_tech = tech
            
            return best_tech['tech_id'] if best_tech is not None else "tech_auto"
            
        except Exception as e:
            logger.error(f"Assignment error: {e}")
            return "tech_auto"

# Initialize assignment engine
assignment_engine = AIAssignmentEngine(data_manager)

# Transition logger
def log_transition(ticket: Ticket, from_status: str, to_status: str, actor: str = 'system', note: Optional[str] = None):
    try:
        hist = ticket.history or []
        hist.append({
            'action': 'status_changed',
            'from': from_status,
            'to': to_status,
            'actor': actor,
            'note': note,
            'timestamp': datetime.utcnow().isoformat()
        })
        ticket.history = hist
        if to_status == 'closed' and not ticket.resolved_at:
            ticket.resolved_at = datetime.utcnow()
    except Exception as e:
        logger.error(f"Transition logging failed: {e}")

# Logging utility
def log_query(user_input: str, result: Dict):
    """Log query for analytics and training"""
    try:
        # First attempt: include validation_error if column exists
        try:
            query_log = QueryLog(
                user_input=user_input,
                intent=result.get('intent'),
                confidence=result.get('confidence'),
                extracted_info=result.get('extracted_info'),
                response_message=result.get('response_message'),
                ai_model_used=result.get('ai_model_used'),
                needs_review=result.get('needs_review', False),
                raw_ai_response=result.get('raw_ai_response'),
                validation_error=result.get('validation_error'),
                prompt_variant=result.get('prompt_variant'),
                model_variant=result.get('model_variant')
            )
            db.session.add(query_log)
            db.session.commit()
        except Exception:
            db.session.rollback()
            # Retry without validation_error for older DBs
            query_log = QueryLog(
                user_input=user_input,
                intent=result.get('intent'),
                confidence=result.get('confidence'),
                extracted_info=result.get('extracted_info'),
                response_message=result.get('response_message'),
                ai_model_used=result.get('ai_model_used'),
                needs_review=result.get('needs_review', False),
                raw_ai_response=result.get('raw_ai_response')
            )
            db.session.add(query_log)
            db.session.commit()
    except Exception as e:
        logger.error(f"Logging error: {e}")

# ---------------- Active Learning Endpoints ----------------
def _require_admin():
    if ADMIN_TOKEN:
        token = request.headers.get('X-Admin-Token') or request.args.get('admin_token')
        if token != ADMIN_TOKEN:
            return False
    return True

@app.route('/admin/review_items', methods=['GET'])
def get_review_items():
    try:
        if not _require_admin():
            return jsonify({'ok': False, 'error': 'unauthorized'}), 401
        min_conf = float(request.args.get('min_conf', '0.6'))
        limit = int(request.args.get('limit', '100'))
        q = QueryLog.query.filter((QueryLog.confidence == None) | (QueryLog.confidence < min_conf) | (QueryLog.needs_review == True))\
            .order_by(QueryLog.timestamp.desc())\
            .limit(limit)
        items = []
        for r in q:
            items.append({
                'id': r.id,
                'timestamp': r.timestamp.isoformat() if r.timestamp else None,
                'user_input': r.user_input,
                'pred_intent': r.intent,
                'confidence': float(r.confidence) if r.confidence is not None else None,
                'extracted_info': r.extracted_info,
                'ai_model_used': r.ai_model_used,
                'gate_intent': getattr(r, 'gate_intent', None),
                'gate_confidence': getattr(r, 'gate_confidence', None),
                'used_gate': getattr(r, 'used_gate', None),
                'prompt_variant': getattr(r, 'prompt_variant', None),
                'model_variant': getattr(r, 'model_variant', None),
                'response_message': r.response_message,
            })
        return jsonify({'ok': True, 'items': items})
    except Exception as e:
        logger.error(f"get_review_items error: {e}")
        return jsonify({'ok': False, 'error': str(e)}), 500

# ---------------- Analytics Dashboard ----------------
def _safe_dt(date_like):
    try:
        return date_like.date()
    except Exception:
        return None

def _get_self_train_counts():
    try:
        data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
        log_path = os.path.join(data_dir, 'self_train_log.csv')
        total = 0
        today = time.strftime('%Y-%m-%d')
        today_count = 0
        if os.path.exists(log_path):
            with open(log_path, 'r', encoding='utf-8') as f:
                next(f, None)
                for line in f:
                    try:
                        ts, cnt = line.strip().split(',')
                        total += 1
                        if ts.startswith(today):
                            today_count += 1
                    except Exception:
                        continue
        # Also include in-process count
        if _self_train_state['date'] == today:
            today_count = max(today_count, _self_train_state.get('count', 0))
        return {'today_count': today_count, 'total_events': total, 'inproc_today': _self_train_state.get('count', 0)}
    except Exception as e:
        logger.debug(f"self-train count error: {e}")
        return {'today_count': 0, 'total_events': 0, 'inproc_today': 0}

@app.route('/analytics_dashboard', methods=['GET'])
def analytics_dashboard():
    try:
        # Tickets summary
        total_tickets = Ticket.query.count()
        open_tickets = Ticket.query.filter(Ticket.status != 'closed').count()
        closed_tickets = Ticket.query.filter(Ticket.status == 'closed').count()

        # Queries summary
        total_queries = QueryLog.query.count()
        needing_review = QueryLog.query.filter((QueryLog.confidence == None) | (QueryLog.confidence < 0.5) | (QueryLog.needs_review == True)).count()
        avg_conf = db.session.query(db.func.avg(QueryLog.confidence)).scalar() or 0.0
        gate_hits = QueryLog.query.filter(QueryLog.used_gate == True).count()
        gate_hit_rate = (gate_hits / total_queries) if total_queries else 0.0

        # Review volume last 14 days
        since_days = 14
        since_ts = datetime.utcnow() - timedelta(days=since_days)
        logs_recent = QueryLog.query.filter(QueryLog.created_at >= since_ts).all()
        by_day = {}
        acc_by_day = {}
        cnt_by_day = {}
        # accuracy proxy: not needing_review and no validation_error
        for r in logs_recent:
            d = r.created_at.date() if hasattr(r.created_at, 'date') else None
            if not d:
                continue
            by_day[d] = by_day.get(d, 0) + (1 if (getattr(r, 'needs_review', False) or (getattr(r, 'confidence', 0) or 0) < 0.5) else 0)
            cnt_by_day[d] = cnt_by_day.get(d, 0) + 1
            correct = 0
            try:
                if not getattr(r, 'needs_review', False) and not getattr(r, 'validation_error', None):
                    correct = 1
            except Exception:
                pass
            acc_by_day[d] = acc_by_day.get(d, 0) + correct

        days = [ (since_ts + timedelta(days=i)).date() for i in range(since_days+1) ]
        review_volume = [ {'date': d.isoformat(), 'count': int(by_day.get(d, 0)) } for d in days ]
        accuracy_trend = []
        for d in days:
            n = cnt_by_day.get(d, 0)
            acc = (acc_by_day.get(d, 0) / n) if n else None
            accuracy_trend.append({'date': d.isoformat(), 'accuracy': round(acc,4) if acc is not None else None, 'n': n})

        # Calibration bins (reliability diagram)
        bins = [{'lo': i/10, 'hi': (i+1)/10, 'sum_conf':0.0, 'n':0, 'correct':0} for i in range(10)]
        cal_logs = QueryLog.query.filter(QueryLog.confidence != None).all()
        for r in cal_logs:
            c = max(0.0, min(float(r.confidence or 0.0), 0.9999))
            idx = int(c*10)
            b = bins[idx]
            b['sum_conf'] += c
            b['n'] += 1
            # correctness proxy
            corr = (not getattr(r, 'needs_review', False)) and (not getattr(r, 'validation_error', None))
            if corr:
                b['correct'] += 1
        calibration = []
        for b in bins:
            avg_conf = (b['sum_conf']/b['n']) if b['n'] else None
            acc = (b['correct']/b['n']) if b['n'] else None
            calibration.append({'bin': f"{b['lo']:.1f}-{b['hi']:.1f}", 'avg_confidence': avg_conf, 'accuracy': acc, 'n': b['n']})

        data = {
            'tickets': {'total': total_tickets, 'open': open_tickets, 'closed': closed_tickets},
            'queries': {'total': total_queries, 'needing_review': needing_review, 'avg_confidence': avg_conf, 'gate_hit_rate': gate_hit_rate},
            'review_volume': review_volume,
            'accuracy_trend': accuracy_trend,
            'calibration': calibration,
            'self_train': _get_self_train_counts(),
        }
        return jsonify(data)
    except Exception as e:
        logger.error(f"analytics_dashboard error: {e}")
        return jsonify({'error':'analytics_failed','detail':str(e)}), 500

# ---------------- Simple RAG (TF-IDF) ----------------
_rag_vectorizer = None
_rag_matrix = None
_rag_docs = []  # list of {id, type, title, text, source}

def _read_text_file(path:str) -> str:
    try:
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    except Exception:
        return ''

def _collect_sop_docs():
    docs = []
    sops_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'sops')
    if os.path.isdir(sops_dir):
        for name in os.listdir(sops_dir):
            p = os.path.join(sops_dir, name)
            if os.path.isfile(p) and any(name.lower().endswith(ext) for ext in ('.md','.txt','.html','.csv','.json')):
                txt = _read_text_file(p)
                if txt.strip():
                    docs.append({'id': f'sop:{name}', 'type':'sop', 'title': name, 'text': txt, 'source': p})
    return docs

def _collect_ticket_docs(limit:int=200):
    docs = []
    try:
        q = Ticket.query.order_by(Ticket.created_at.desc()).limit(limit).all()
        for t in q:
            title = f"Ticket #{t.id} - {t.title or t.description or ''}"
            text = ' '.join([x for x in [t.title, t.description, getattr(t, 'ai_analysis', '')] if x])
            if text:
                docs.append({'id': f'ticket:{t.id}', 'type':'ticket', 'title': title, 'text': text, 'source': f'ticket:{t.id}'})
    except Exception:
        pass
    return docs

def _build_rag_index():
    global _rag_vectorizer, _rag_matrix, _rag_docs
    try:
        docs = _collect_sop_docs() + _collect_ticket_docs()
        texts = [d['text'] for d in docs]
        if not texts:
            _rag_vectorizer = None
            _rag_matrix = None
            _rag_docs = []
            return {'documents': 0}
        vect = TfidfVectorizer(max_features=50000, ngram_range=(1,2))
        mat = vect.fit_transform(texts)
        _rag_vectorizer = vect
        _rag_matrix = mat
        _rag_docs = docs
        return {'documents': len(docs)}
    except Exception as e:
        logger.error(f"RAG index build failed: {e}")
        _rag_vectorizer = None
        _rag_matrix = None
        _rag_docs = []
        return {'documents': 0, 'error': str(e)}

@app.route('/rag/reindex', methods=['POST'])
def rag_reindex():
    if ADMIN_TOKEN:
        token = request.headers.get('X-Admin-Token') or request.args.get('admin_token')
        if token != ADMIN_TOKEN:
            return jsonify({'ok': False, 'error': 'unauthorized'}), 401
    info = _build_rag_index()
    return jsonify({'ok': True, 'info': info})

@app.route('/rag/search', methods=['GET'])
def rag_search():
    q = (request.args.get('q') or '').strip()
    k = int(request.args.get('k', '5'))
    if not q:
        return jsonify({'ok': False, 'error': 'query_required'}), 400
    if not _rag_vectorizer or _rag_matrix is None or not _rag_docs:
        _build_rag_index()
    if not _rag_vectorizer or _rag_matrix is None or not _rag_docs:
        return jsonify({'ok': True, 'results': []})
    try:
        qv = _rag_vectorizer.transform([q])
        sims = cosine_similarity(qv, _rag_matrix)[0]
        idxs = sims.argsort()[::-1][:k]
        results = []
        for i in idxs:
            d = _rag_docs[i]
            results.append({
                'id': d['id'],
                'type': d['type'],
                'title': d['title'],
                'score': float(sims[i]),
                'preview': d['text'][:400]
            })
        return jsonify({'ok': True, 'results': results})
    except Exception as e:
        logger.error(f"rag_search error: {e}")
        return jsonify({'ok': False, 'error': str(e)}), 500

@app.route('/admin/label', methods=['POST'])
def post_label():
    try:
        if not _require_admin():
            return jsonify({'ok': False, 'error': 'unauthorized'}), 401
        data = request.get_json() or {}
        log_id = data.get('id')
        labeled_intent = (data.get('intent') or '').strip()
        labeled_entities = {
            'machine_id': (data.get('machine_id') or '').strip(),
            'problem_type': (data.get('problem_type') or '').strip(),
            'severity': (data.get('severity') or '').strip(),
            'location': (data.get('location') or '').strip()
        }
        note = (data.get('note') or '').strip()
        if not log_id or not labeled_intent:
            return jsonify({'ok': False, 'error': 'id and intent are required'}), 400

        row = QueryLog.query.get(log_id)
        if not row:
            return jsonify({'ok': False, 'error': 'QueryLog id not found'}), 404

        # Append to reviews CSV
        reviews_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'reviews.csv')
        os.makedirs(os.path.dirname(reviews_path), exist_ok=True)
        file_exists = os.path.exists(reviews_path)
        with open(reviews_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(['query_log_id', 'utterance', 'intent', 'machine_id', 'problem_type', 'severity', 'location', 'note', 'timestamp'])
            writer.writerow([
                row.id,
                row.user_input,
                labeled_intent,
                labeled_entities['machine_id'],
                labeled_entities['problem_type'],
                labeled_entities['severity'],
                labeled_entities['location'],
                note,
                time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            ])

        # Update row to no longer need review
        try:
            row.needs_review = False
            db.session.commit()
        except Exception:
            db.session.rollback()

        # Online update gate (best-effort)
        updated = False
        try:
            updated = nlu_engine.online_update_gate(row.user_input, labeled_intent)
        except Exception as e:
            logger.warning(f"online update hook failed: {e}")

        return jsonify({'ok': True, 'online_updated': updated})
    except Exception as e:
        logger.error(f"post_label error: {e}")
        return jsonify({'ok': False, 'error': str(e)}), 500

# API Endpoints
@app.route('/', methods=['GET'])
def root():
    return jsonify({
        'message': 'AI Maintenance Backend is running',
        'health': '/health',
        'nlu': '/nlu_parse',
        'data': '/get_data',
        'vision_analyze': '/vision/analyze',
        'webar_sop': '/webar/sop',
        'logs_parse': '/logs/parse',
        'rag_search': '/kb/search',
        'predict_watchlist': '/predict/watchlist'
    })
@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat(),
        'version': '2.0-best',
        'ai_enhanced': True,
        'features': ['advanced_nlu', 'active_learning', 'comprehensive_logging', 'multi_ai_fallback']
    })

@app.route('/nlu_parse', methods=['POST'])
def nlu_parse():
    """Advanced NLU with multi-AI fallback and comprehensive logging"""
    try:
        data = request.get_json() or {}
        user_input = data.get('user_input', '') or data.get('message', '')
        user_input_lower = user_input.lower()
        # Optional controls from frontend
        selected_lang = data.get('lang')
        selected_tone = data.get('tone')
        # A/B testing and gate controls
        prompt_variant = (data.get('prompt_variant') or random.choice(['A', 'B']))
        provider_override = (data.get('provider') or None)
        use_gate = bool(data.get('use_gate', True))
        gate_threshold = data.get('gate_threshold')
        try:
            gate_threshold = float(gate_threshold) if gate_threshold is not None else None
        except Exception:
            gate_threshold = None
        
        if not user_input.strip():
            return jsonify({
                'intent': 'unknown',
                'confidence': 0.0,
                'extracted_info': {},
                'user_input': user_input,
                'response_message': "I didn't hear anything. How can I help you?",
                'ai_model_used': 'validation',
                'needs_review': False
            })
        
        # Get recent tickets for context
        recent_tickets = Ticket.query.order_by(Ticket.timestamp.desc()).limit(3).all()
        tickets_data = [ticket.to_dict() for ticket in recent_tickets]
        
        # Process query with variants
        result = nlu_engine.process_query(
            user_input,
            tickets_data,
            prompt_variant=prompt_variant,
            provider_override=provider_override,
            use_gate=use_gate,
            gate_threshold=gate_threshold
        )
        # Basic tone control (frontend also handles TTS language)
        # Optionally vary tone (keep output clean; no mode tag)
        if selected_tone == 'technical':
            result['response_message'] = nlu_engine.humanize_message(
                result.get('response_message', ''),
                result.get('intent', 'unknown'),
                float(result.get('confidence') or 0.0),
                tone='default'
            )
        elif selected_tone == 'friendly':
            result['response_message'] = nlu_engine.humanize_message(
                result.get('response_message', ''),
                result.get('intent', 'unknown'),
                float(result.get('confidence') or 0.0),
                tone='friendly'
            )
        
        # Humanize responses and optionally perform actions
        intent = (result or {}).get('intent') or 'unknown'
        extracted = (result or {}).get('extracted_info') or {}
        location_hint = (extracted.get('location') or '').strip()
        problem_type = (extracted.get('problem_type') or extracted.get('issue') or 'Unknown').strip()
        machine_id_hint = (extracted.get('machine_id') or extracted.get('machine') or 'Unknown').strip()
        severity_hint = (extracted.get('severity') or 'medium').strip().lower()

        # Friendlier greeting
        if intent == 'greeting':
            opening = "Hi there!"
            if location_hint:
                opening += f" How can I help at {location_hint}?"
            else:
                opening += " I'm your maintenance assistant — tell me a machine, location, or issue and I'll take it from there."
            result['response_message'] = opening

        # CSV-backed list request (covers "all ids", "list ids", etc.)
        if any(k in user_input_lower for k in ['all ids','all id','list ids','list id','machine ids','machine id','give me all ids']):
            try:
                cards = data_manager.get_machine_cards(limit=500)
                ids = [c.get('id') or c.get('machine_id') or c.get('name') for c in cards]
                ids = [str(x) for x in ids if x]
                if ids:
                    preview = ", ".join(ids[:50])
                    suffix = " … (showing first 50)" if len(ids) > 50 else ""
                    result['response_message'] = (
                        f"Here are machine IDs I can see: {preview}{suffix}\n"
                        "You can narrow down by saying \"Plant C\" or a machine like \"Machine-12\"."
                    )
                    result['intent'] = 'query_data'
                    try:
                        result['confidence'] = max(float(result.get('confidence', 0.0)), 0.7)
                    except Exception:
                        result['confidence'] = 0.7
                else:
                    result['response_message'] = (
                        "I couldn’t find machine IDs yet. If your CSV is large, try a specific plant (e.g., Plant C)."
                    )
            except Exception:
                pass

        # Enrich query_data with location summary if provided
        if intent == 'query_data' and location_hint:
            try:
                summary = data_manager.summarize_by_location(location_hint)
                machines = summary.get('total_machines', 0)
                open_tix = summary.get('open_tickets', 0)
                top_names = summary.get('machine_names', [])
                recent = summary.get('recent_tickets', [])
                human = [
                    f"Here's what I see for {summary.get('location', location_hint)}:",
                    f"• Machines: {machines}",
                    f"• Open tickets: {open_tix}",
                    f"• Top machines: {', '.join(top_names) if top_names else '—'}",
                    f"• Recent tickets:{recent[0] if recent else 'None'}"
                ]
                result['response_message'] = "\n".join(human)
            except Exception as _:
                pass

        # Auto-create ticket on report_issue (as requested). Guard with opt-out flag.
        auto_create = (data.get('auto_create', True) is True)
        if intent == 'report_issue' and auto_create:
            try:
                # Generate ticket ID
                ticket_count = Ticket.query.count()
                ticket_id = f"TKT-{datetime.now().strftime('%Y')}-{str(ticket_count + 1).zfill(4)}"

                # Assign technician
                assigned_tech = assignment_engine.assign_technician(
                    machine_id_hint or 'Unknown',
                    problem_type or 'Unknown',
                    severity_hint or 'medium',
                    location_hint or 'Unknown'
                )

                # Create Ticket row
                ticket = Ticket(
                    ticket_id=ticket_id,
                    machine_id=machine_id_hint or 'Unknown',
                    problem_type=problem_type or 'Unknown',
                    severity=severity_hint or 'medium',
                    priority=compute_priority(severity_hint),
                    location=location_hint or 'Unknown',
                    reported_by=data.get('reported_by', 'operator'),
                    assigned_to=assigned_tech,
                    attachments=data.get('attachments', []),
                    ai_analysis={
                        'intent': intent,
                        'confidence': float(result.get('confidence', 0.75)),
                        'extracted_info': extracted
                    },
                    history=[{
                        'action': 'ticket_created',
                        'actor': data.get('reported_by', 'operator'),
                        'timestamp': datetime.utcnow().isoformat()
                    }]
                )
                db.session.add(ticket)
                db.session.commit()

                eta = '2h' if severity_hint in ['high', 'critical'] else '6h'
                # Augment response payload
                result['ticket_id'] = ticket_id
                result['assigned_to'] = assigned_tech
                result['eta'] = eta
                # Human message
                loc_snip = f" at {location_hint}" if location_hint else ""
                msg = (
                    f"Thanks, I've created ticket {ticket_id} for '{problem_type}' on {machine_id_hint}{loc_snip}. "
                    f"Assigned to {assigned_tech} (ETA {eta}). I'll keep you posted on progress."
                )
                result['response_message'] = msg
            except Exception as _ex:
                db.session.rollback()
                # Keep original message but be human about the failure
                result['response_message'] = (
                    "I tried to create a ticket but hit a hiccup. Please try again or give me a few more details (machine, issue, severity)."
                )
        
        # Log query for analytics
        log_query(user_input, result)
        
        # Add helpful suggestion for low confidence
        if result.get('needs_review', False):
            original_message = result['response_message']
            result['response_message'] = (
                f"{original_message} If I missed something, a few specifics like machine ID, location, or severity really help."
            )
        
        # Persist this as a labeled training example for future improvement
        try:
            _append_labeled_utterance(
                utterance=user_input,
                intent='report_issue',
                extracted={
                    'machine_id': machine_id_hint,
                    'problem_type': problem_type,
                    'severity': severity_hint,
                    'location': location_hint
                }
            )
        except Exception as _:
            pass
        
        # Notify stakeholders (email/SMS) on ticket creation
        try:
            _notify_on_ticket(ticket)
        except Exception as _:
            pass
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"NLU Parse error: {e}")
        error_response = {
            'intent': 'unknown',
            'confidence': 0.0,
            'extracted_info': {},
            'user_input': user_input,
            'response_message': "I'm having trouble understanding right now. Could you try rephrasing that?",
            'ai_model_used': 'error_fallback',
            'needs_review': True,
            'error': str(e)
        }
        return jsonify(error_response), 200

@app.route('/submit_ticket', methods=['POST'])
def submit_ticket():
    """Enhanced ticket submission with AI analysis"""
    try:
        data = request.get_json() or {}

        # Generate ticket ID
        ticket_count = Ticket.query.count()
        ticket_id = f"TKT-{datetime.now().strftime('%Y')}-{str(ticket_count + 1).zfill(4)}"

        # Get AI assignment
        assigned_tech = assignment_engine.assign_technician(
            data.get('machine_id', 'Unknown'),
            data.get('problem_type', 'Unknown'),
            data.get('severity', 'medium'),
            data.get('location', 'Unknown')
        )

        # Create ticket
        ai_analysis_payload = data.get('ai_analysis') or {
            'intent': data.get('intent', 'report_issue'),
            'confidence': float(data.get('confidence', 0.75)),
            'extracted_info': {
                'machine_id': data.get('machine_id'),
                'problem_type': data.get('problem_type'),
                'severity': data.get('severity', 'medium'),
                'location': data.get('location')
            }
        }
        ticket = Ticket(
            ticket_id=ticket_id,
            machine_id=data.get('machine_id', 'Unknown'),
            problem_type=data.get('problem_type', 'Unknown'),
            severity=data.get('severity', 'medium'),
            priority=compute_priority(data.get('severity', 'medium')),
            location=data.get('location', 'Unknown'),
            reported_by=data.get('reported_by', 'operator'),
            assigned_to=assigned_tech,
            attachments=data.get('attachments', []),
            ai_analysis=ai_analysis_payload,
            history=[{
                'action': 'ticket_created',
                'actor': data.get('reported_by', 'operator'),
                'timestamp': datetime.utcnow().isoformat()
            }]
        )

        db.session.add(ticket)
        db.session.commit()

        # Provide additional fields expected by the frontend
        severity = data.get('severity', 'medium')
        eta = '2h' if severity in ['high', 'critical'] else '6h'
        return jsonify({
            'success': True,
            'ticket_id': ticket_id,
            'assigned_to': assigned_tech,
            'eta': eta,
            'machine_id': ticket.machine_id,
            'problem_type': ticket.problem_type,
            'severity': ticket.severity,
            'priority': ticket.priority,
            'location': ticket.location,
            'message': f'Ticket {ticket_id} created successfully and assigned to {assigned_tech}.'
        })

    except Exception as e:
        db.session.rollback()
        logger.error(f"Ticket submission error: {e}")
        return jsonify({'error': 'Failed to create ticket. Please try again.'}), 500

@app.route('/tickets/<ticket_id>/status', methods=['PATCH', 'POST'])
def update_ticket_status(ticket_id: str):
    """Update ticket status and log transition. Body: { status, actor?, note? }"""
    try:
        data = request.get_json() or {}
        new_status = (data.get('status') or '').strip().lower()
        actor = data.get('actor', 'operator')
        note = data.get('note')
        if new_status not in ['open', 'in_progress', 'closed', 'on_hold']:
            return jsonify({'error': 'Invalid status'}), 400
        ticket = Ticket.query.filter_by(ticket_id=ticket_id).first()
        if not ticket:
            return jsonify({'error': 'Ticket not found'}), 404
        old_status = (ticket.status or 'open').lower()
        if old_status == new_status:
            return jsonify({'message': 'No status change', 'ticket': ticket.to_dict()})
        ticket.status = new_status
        log_transition(ticket, old_status, new_status, actor, note)
        db.session.commit()
        return jsonify({'message': 'Status updated', 'ticket': ticket.to_dict()})
    except Exception as e:
        db.session.rollback()
        logger.error(f"Status update error: {e}")
        return jsonify({'error': 'Failed to update status'}), 500

@app.route('/get_data', methods=['GET'])
def get_data():
    """Get comprehensive system data"""
    try:
        # Get recent tickets
        recent_tickets = Ticket.query.order_by(Ticket.timestamp.desc()).limit(10).all()
        tickets_data = [ticket.to_dict() for ticket in recent_tickets]
        
        # Get data from CSVs
        machines_data = data_manager.get_machine_cards()
        technicians_data = data_manager.techs_df.to_dict('records') if not data_manager.techs_df.empty else []
        sys_sum = data_manager.get_system_summary()
        
        return jsonify({
            'machines': machines_data,
            'technicians': technicians_data,
            'recent_tickets': tickets_data,
            'summary': {
                'total_machines': len(machines_data),
                'total_technicians': len(technicians_data),
                'total_tickets': len(tickets_data),
                'open_tickets': len([t for t in tickets_data if t['status'] == 'open']),
                'latest_sensor_timestamp': sys_sum.get('latest_sensor_timestamp')
            }
        })
        
    except Exception as e:
        logger.error(f"Get data error: {e}")
        return jsonify({'error': 'Failed to fetch data'}), 500


# -------- Visual triage stub (images/videos) --------
@app.route('/vision/analyze', methods=['POST'])
def vision_analyze():
    try:
        payload = request.get_json() or {}
        image_b64 = payload.get('image_base64', '')
        if not image_b64:
            return jsonify({'error': 'image_base64 required'}), 400
        # Accept data URLs or raw base64
        if image_b64.startswith('data:'):
            image_b64 = image_b64.split(',', 1)[1]
        img_bytes = base64.b64decode(image_b64)
        # Lightweight placeholder: echo back and fake detections
        labels = ['belt', 'bearing', 'leak', 'panel', 'wire']
        detections = [{
            'label': random.choice(labels),
            'score': round(random.uniform(0.65, 0.97), 2)
        } for _ in range(random.randint(1, 3))]
        annotated_data_url = 'data:image/png;base64,' + base64.b64encode(img_bytes).decode('utf-8')
        return jsonify({'detections': detections, 'annotated_image': annotated_data_url})
    except Exception as e:
        logger.error(f"Vision analyze error: {e}\n{traceback.format_exc()}")
        return jsonify({'error': 'Failed to analyze image'}), 500


# -------- WebAR SOP steps stub --------
@app.route('/webar/sop', methods=['GET'])
def webar_sop():
    try:
        machine_id = request.args.get('machine_id', 'Machine-1')
        steps = [
            f"Verify power isolation on {machine_id}",
            "Open safety guard",
            "Inspect belt alignment",
            "Tighten mounting bolts",
            "Restore power and test run"
        ]
        return jsonify({'machine_id': machine_id, 'steps': steps})
    except Exception as e:
        return jsonify({'error': 'Failed to fetch SOP steps'}), 500


# -------- Logs OCR/parse stub --------
@app.route('/logs/parse', methods=['POST'])
def logs_parse():
    try:
        payload = request.get_json() or {}
        text = payload.get('text', '')
        if not text:
            return jsonify({'error': 'text required'}), 400
        # Simple regex mappers as placeholder
        machine = None
        m = _re.search(r"Machine[-\s#]*(\d+)", text, _re.I)
        if m:
            machine = f"Machine-{m.group(1)}"
        severity = 'high' if _re.search(r"critical|fault|alarm|emergency", text, _re.I) else 'medium'
        error_codes = _re.findall(r"E\d{3,4}", text)
        return jsonify({
            'machine_id': machine,
            'severity': severity,
            'error_codes': error_codes,
            'confidence': 0.7 if machine else 0.5
        })
    except Exception as e:
        logger.error(f"Logs parse error: {e}")
        return jsonify({'error': 'Failed to parse logs'}), 500


# -------- Knowledge-base RAG search stub --------
@app.route('/kb/search', methods=['POST'])
def kb_search():
    try:
        payload = request.get_json() or {}
        query = payload.get('query', '')
        if not query:
            return jsonify({'error': 'query required'}), 400
        # Placeholder: echo with fake citations
        results = [{
            'answer': f"Summary for: {query}",
            'citations': [
                {'ticket_id': 'TKT-2025-0007', 'snippet': 'Replaced belt; tension at 45N.'},
                {'ticket_id': 'TKT-2025-0012', 'snippet': 'Cleared E103 overheat by cleaning vents.'}
            ]
        }]
        return jsonify({'results': results})
    except Exception as e:
        logger.error(f"KB search error: {e}")
        return jsonify({'error': 'Failed to search knowledge base'}), 500


# -------- Predictive maintenance lite stub --------
@app.route('/predict/watchlist', methods=['GET'])
def predict_watchlist():
    try:
        # Placeholder: return few machines with random risk
        machines = (data_manager.machines_df['machine_id'].tolist() if not data_manager.machines_df.empty else [
            'Machine-1', 'Machine-2', 'Machine-3'
        ])
        watch = [{
            'machine_id': mid,
            'risk_score': round(random.uniform(0.0, 1.0), 2),
            'updated_at': datetime.utcnow().isoformat()
        } for mid in machines[:10]]
        watch.sort(key=lambda x: x['risk_score'], reverse=True)
        return jsonify({'watchlist': watch})
    except Exception as e:
        logger.error(f"Predict watchlist error: {e}")
        return jsonify({'error': 'Failed to generate watchlist'}), 500

# (Removed duplicate analytics_dashboard; enhanced implementation is defined earlier.)

@app.route('/admin/flagged_queries', methods=['GET'])
def get_flagged_queries():
    """Get queries flagged for review"""
    try:
        flagged = QueryLog.query.filter_by(needs_review=True).order_by(QueryLog.timestamp.desc()).limit(50).all()
        return jsonify({
            'flagged_queries': [q.to_dict() for q in flagged],
            'count': len(flagged)
        })
    except Exception as e:
        logger.error(f"Flagged queries error: {e}")
        return jsonify({'error': 'Failed to fetch flagged queries'}), 500


@app.route('/events')
def sse_events():
    """Server-Sent Events stream for lightweight live updates."""
    def event_stream():
        while True:
            try:
                summary = data_manager.get_system_summary()
                recent = Ticket.query.order_by(Ticket.timestamp.desc()).limit(5).all()
                payload = {
                    'summary': summary,
                    'recent_tickets': [t.to_dict() for t in recent],
                    'healthy': True,
                    'ts': datetime.utcnow().isoformat()
                }
                yield f"data: {json.dumps(payload)}\n\n"
            except Exception as e:
                logger.error(f"SSE error: {e}")
                yield f"data: {json.dumps({'healthy': False, 'error': str(e)})}\n\n"
            time.sleep(5)
    from flask import Response, stream_with_context
    headers = {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        'Connection': 'keep-alive',
        'X-Accel-Buffering': 'no'
    }
    return Response(stream_with_context(event_stream()), headers=headers)

# Create logs directory
os.makedirs(os.path.join(BACKEND_DIR, 'logs'), exist_ok=True)

if __name__ == '__main__':
    with app.app_context():
        # Ensure DB schema is compatible; if not, recreate
        db.create_all()
        try:
            # Probe columns that may be missing in older DBs
            _ = Ticket.query.first()
            # Try accessing ai_analysis to surface missing-column errors if any
            _ = db.session.execute(_sql_text("SELECT ai_analysis, visual_guide_url FROM tickets LIMIT 1"))
        except Exception as e:
            logger.warning(f"Recreating SQLite DB due to schema mismatch: {e}")
            try:
                # Derive DB file path for sqlite:/// URIs
                uri = app.config['SQLALCHEMY_DATABASE_URI']
                if uri.startswith('sqlite:///'):
                    db_file = uri.replace('sqlite:///', '')
                    if not os.path.isabs(db_file):
                        db_file = os.path.join(PROJECT_ROOT, db_file)
                    if os.path.exists(db_file):
                        os.remove(db_file)
                db.create_all()
            except Exception as e2:
                logger.error(f"Failed to recreate DB: {e2}")
        # Lightweight in-app migration: add/backfill priority if missing
        try:
            try:
                db.session.execute(_sql_text("SELECT priority FROM tickets LIMIT 1"))
            except Exception:
                logger.info("Applying migration: adding tickets.priority and backfilling from severity")
                db.session.execute(_sql_text("ALTER TABLE tickets ADD COLUMN priority VARCHAR(20) DEFAULT 'Medium'"))
                # Backfill based on severity
                db.session.execute(_sql_text("UPDATE tickets SET priority = CASE LOWER(severity) WHEN 'critical' THEN 'High' WHEN 'high' THEN 'High' WHEN 'low' THEN 'Low' ELSE 'Medium' END WHERE priority IS NULL OR priority = ''"))
                db.session.commit()
        except Exception as mig_e:
            logger.error(f"Priority migration failed (continuing): {mig_e}")
        # Lightweight in-app migration: add resolved_at if missing
        try:
            try:
                db.session.execute(_sql_text("SELECT resolved_at FROM tickets LIMIT 1"))
            except Exception:
                logger.info("Applying migration: adding tickets.resolved_at")
                db.session.execute(_sql_text("ALTER TABLE tickets ADD COLUMN resolved_at DATETIME"))
                db.session.commit()
        except Exception as mig2_e:
            logger.error(f"resolved_at migration failed (continuing): {mig2_e}")
        logger.info("Database initialized")
    
    logger.info("Starting Best Enhanced Maintenance Bot v2.0")
    app.run(debug=True, host='127.0.0.1', port=5000)

def _notify_on_ticket(ticket_obj):
    """Send notifications (email/SMS) when a ticket is created.
    Controlled via env:
      Email: SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASS, SMTP_FROM, NOTIFY_EMAILS (comma list)
      SMS:   TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM, NOTIFY_SMS_NUMBERS (comma list)
    """
    try:
        # Normalize ticket dict
        if hasattr(ticket_obj, 'to_dict'):
            t = ticket_obj.to_dict()
        elif isinstance(ticket_obj, dict):
            t = ticket_obj
        else:
            return
        
        subject = f"New Maintenance Ticket {t.get('ticket_id')}"
        body_lines = [
            subject,
            f"Machine: {t.get('machine_id')}",
            f"Issue: {t.get('problem_type')} (Severity: {t.get('severity')}, Priority: {t.get('priority')})",
            f"Location: {t.get('location')}",
            f"Assigned To: {t.get('assigned_to')}",
            f"Status: {t.get('status', 'open')}",
            f"Reported By: {t.get('reported_by', 'operator')}",
            f"Timestamp: {t.get('timestamp')}",
        ]
        body = "\n".join(body_lines)
        
        # Email notifications
        notify_emails = [e.strip() for e in (os.getenv('NOTIFY_EMAILS') or '').split(',') if e.strip()]
        if notify_emails:
            try:
                smtp_host = os.getenv('SMTP_HOST')
                smtp_port = int(os.getenv('SMTP_PORT', '587'))
                smtp_user = os.getenv('SMTP_USER')
                smtp_pass = os.getenv('SMTP_PASS')
                smtp_from = os.getenv('SMTP_FROM') or smtp_user
                if smtp_host and smtp_user and smtp_pass and smtp_from:
                    msg = EmailMessage()
                    msg['Subject'] = subject
                    msg['From'] = smtp_from
                    msg['To'] = ', '.join(notify_emails)
                    msg.set_content(body)
                    context = ssl.create_default_context()
                    with smtplib.SMTP(smtp_host, smtp_port) as server:
                        server.starttls(context=context)
                        server.login(smtp_user, smtp_pass)
                        server.send_message(msg)
                else:
                    logger.warning("Email notify skipped: SMTP env not fully configured")
            except Exception as e:
                logger.warning(f"Email notify failed: {e}")
        
        # SMS notifications via Twilio REST API
        notify_phones = [p.strip() for p in (os.getenv('NOTIFY_SMS_NUMBERS') or '').split(',') if p.strip()]
        if notify_phones:
            try:
                sid = os.getenv('TWILIO_ACCOUNT_SID')
                token = os.getenv('TWILIO_AUTH_TOKEN')
                sms_from = os.getenv('TWILIO_FROM')
                if sid and token and sms_from:
                    url = f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
                    for to in notify_phones:
                        try:
                            resp = requests.post(
                                url,
                                data={
                                    'To': to,
                                    'From': sms_from,
                                    'Body': body
                                },
                                auth=(sid, token),
                                timeout=10
                            )
                            if resp.status_code >= 300:
                                logger.warning(f"Twilio SMS failed for {to}: {resp.status_code} - {resp.text}")
                        except Exception as ie:
                            logger.warning(f"Twilio SMS error for {to}: {ie}")
                else:
                    logger.warning("SMS notify skipped: Twilio env not fully configured")
            except Exception as e:
                logger.warning(f"SMS notify failed: {e}")
    except Exception as e:
        logger.warning(f"Notify handler error: {e}")

def compute_priority(severity: Optional[str]) -> str:
    """Map severity text to a priority label. Safe default is 'Medium'."""
    try:
        s = (severity or '').strip().lower()
        if s in ('critical', 'severe', 'p0'):
            return 'Critical'
        if s in ('high', 'urgent', 'p1'):
            return 'High'
        if s in ('medium', 'med', 'p2'):
            return 'Medium'
        if s in ('low', 'minor', 'p3'):
            return 'Low'
        return 'Medium'
    except Exception:
        return 'Medium'
