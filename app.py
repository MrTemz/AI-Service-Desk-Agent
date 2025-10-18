# app.py
from flask import Flask, request, jsonify, session, render_template, redirect, url_for, send_file
from flask_restful import Api, Resource
from flask_sqlalchemy import SQLAlchemy
from langgraph.graph import StateGraph
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.tools import tool
from sqlalchemy import text, inspect, select  # Import inspect AND select
from sqlalchemy.exc import SQLAlchemyError, OperationalError, IntegrityError
from datetime import datetime
import time  # Import the time module
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import uuid
import random
import re  # Import re for splitting
from langchain_groq import ChatGroq
from groq import APIError as GroqAPIError  # Import Groq APIError
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Sequence, Optional
import operator
import traceback
import json  # Import json for serializing tool calls
import requests  # For Freshservice API calls
from datetime import timedelta  # Import timedelta
from flask_cors import CORS
import re  # Import re for regular expressions

from functools import wraps  # For authorization decorators
from langchain_openai import ChatOpenAI  # Import ChatOpenAI
from playwright.sync_api import sync_playwright, Error as PlaywrightError
# --- RAG Imports ---
import chromadb

# --- Voice Feature Imports ---
import speech_recognition as sr
from gtts import gTTS
from pydub import AudioSegment
from PyPDF2 import PdfReader  # For RAG PDF processing
# For RAG Excel processing (already used in populate_vector_store.py)
import pandas as pd
# For fetching web content for RAG, aliased to avoid conflict
import requests as rag_requests
from bs4 import BeautifulSoup  # For parsing HTML for RAG
from sentence_transformers import SentenceTransformer

# --- Model Imports ---
# Import models and password checking function from the separate models.py file
from models import ChatLog, User, FeedbackLog, DocumentRating, Base as ModelsBase

# Import planner agent components
from agents.planner_agent import get_planner_agent, prompt as planner_prompt

# --- Configuration File for Keyword Team Map ---
KEYWORD_TEAM_MAP_CONFIG_FILE = "team_keyword_config.json"


def _load_keyword_team_map_from_file(file_path: str) -> dict:
    """Loads the keyword-to-team mapping from a JSON file."""
    # Minimal fallback if file is missing/corrupt, ensuring Service Desk is always an option.
    default_map = {
        "Service Desk": {"keywords": ["default", "general it issue", "help"], "group_id": 8000336915}
    }
    try:
        if not os.path.exists(file_path):
            print(
                f"WARNING: Keyword team map file '{file_path}' not found. Using a minimal default map.")
            return default_map
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            print(
                f"INFO: Successfully loaded keyword team map from '{file_path}'.")
            return data
    except json.JSONDecodeError as e:
        print(
            f"ERROR: Could not decode JSON from '{file_path}': {e}. Using a minimal default map.")
        return default_map
    except Exception as e:
        print(
            f"ERROR: Could not load keyword team map from '{file_path}': {e}. Using a minimal default map.")
        return default_map


load_dotenv()

# --- RAG Constants ---
CHROMA_PATH = "chroma_db_rag"  # Directory to store ChromaDB data
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # Common embedding model
CHROMA_COLLECTION_NAME = "chat_log_context"  # Name for the collection
TEMP_AUDIO_DIR = "temp_audio"  # Directory for temporary audio files
RAG_BATCH_SIZE = 50  # Batch size for adding documents to ChromaDB during RAG population

# Load the keyword team map at application startup
KEYWORD_TEAM_MAP_DATA = _load_keyword_team_map_from_file(
    KEYWORD_TEAM_MAP_CONFIG_FILE)

# --- Initialize RAG Components ---
embedding_model = None
vector_store = None
try:
    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    print("Embedding model loaded.")

    print(f"Initializing ChromaDB client at path: {CHROMA_PATH}...")
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    print("ChromaDB client initialized.")

    print(
        f"Getting or creating ChromaDB collection: {CHROMA_COLLECTION_NAME}...")
    vector_store = chroma_client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME)
    print(
        f"ChromaDB collection '{CHROMA_COLLECTION_NAME}' ready (Count: {vector_store.count()}).")

except Exception as e:
    print(f"FATAL ERROR initializing RAG components: {e}")
    traceback.print_exc()

# Ensure temp_audio directory exists
if not os.path.exists(TEMP_AUDIO_DIR):
    os.makedirs(TEMP_AUDIO_DIR)
    print(f"Created temporary audio directory: {TEMP_AUDIO_DIR}")

# --- Graph State Definition ---


class GraphState(TypedDict):
    """
    Represents the state of our graph.

    Attributes:
        input: The user's input message (latest).
        messages: Sequence of messages representing the full conversation history.
        planner_decision: The routing decision made by the planner for the current turn.
        transaction_outcome: Indicates the outcome of the transaction node ('escalate' or None).
        retrieved_context: String containing context retrieved from RAG.
        suggested_model_specifier: Optional[str] # e.g., "openai/gpt-4o", "groq", "default"
    """
    session_id: Optional[str]  # The active session ID for the current interaction
    input: str
    messages: Annotated[Sequence[BaseMessage], operator.add]
    # Can be "transaction", "escalation", "greeting", "fallback", "closing"
    planner_decision: Optional[str]
    transaction_outcome: Optional[str]
    retrieved_context: Optional[str]
    suggested_model_specifier: Optional[str]
    ai_escalation_summary: Optional[str]  # Summary from AI before [escalate]
    # Team name suggested by AI in transaction_node
    ai_suggested_escalation_team_name: Optional[str]


# --- Flask App and DB Setup ---
app = Flask(__name__)

# --- CORS Configuration ---
# This is critical for allowing the frontend (which might be served from a different URL)
# to communicate with this backend API and send/receive session cookies.
# The origin(s) should be the exact URL of your frontend application.
# Using a wildcard '*' is NOT allowed when supports_credentials=True.
allowed_origins = [
    "http://localhost:5000",      # For local development when running this app.py
    "http://127.0.0.1:5000",      # Also for local development
    "http://localhost:8000",      # For serving HTML with `python -m http.server`
    "https://ai-oneprompt-qa.apps.non-core-dev.sterlingbank.com", # Deployed QA frontend URL
    "https://ai-service-desk-dev.apps.non-core-dev.sterlingbank.com" # The API's own URL, for robust configuration
]

CORS(app, origins=allowed_origins, supports_credentials=True)
api = Api(app)
app.secret_key = os.getenv("SECRET_KEY", "your-very-secret-key-change-me")

# --- Configuration ---


class Config:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = os.getenv("GROQ_MODEL", "llama3-70b-8192")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")  # Add OpenAI Key
    # Add OpenAI Model (e.g., gpt-4o, gpt-3.5-turbo)
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
    FRESHSERVICE_DOMAIN = os.getenv("FRESHSERVICE_DOMAIN")  # e.g., yourcompany
    FRESHSERVICE_USERNAME = os.getenv(
        "FRESHSERVICE_USERNAME")  # For Basic Auth
    FRESHSERVICE_PASSWORD = os.getenv(
        "FRESHSERVICE_PASSWORD")  # For Basic Auth
    # Default requester email for tickets created by the agent, if not otherwise specified
    DEFAULT_REQUESTER_EMAIL = os.getenv(
        "DEFAULT_REQUESTER_EMAIL", "itservicedesk@example.com")
    LOG_FILES = {
        "escalation": "logs/escalations.txt",
        "chat_audit": "logs/chat_audit_log.txt",
        "login": "logs/login_log.txt",
        "error": "logs/error_log.txt",
        "rag_population": "logs/rag_population.log"  # Added RAG population log file
    }
    SMTP_CONFIG = {
        "server": os.getenv("SMTP_SERVER"),
        "port": int(os.getenv("SMTP_PORT", 587)),
        "username": os.getenv("SMTP_USERNAME"),
        "password": os.getenv("SMTP_PASSWORD"),
        "recipient": os.getenv("ESCALATION_RECIPIENT")
    }
    SQLALCHEMY_DATABASE_URI = os.getenv(
        "DATABASE_URL", "sqlite:///it_helpdesk.db")
    SQLALCHEMY_TRACK_MODIFICATIONS = False


# Ensure log directory exists
log_dir = "logs"
if not os.path.exists(log_dir):
    os.makedirs(log_dir)

app.config.from_object(Config)
# Initialize SQLAlchemy - it should use the Base imported from models.py

# --- Session Cookie Configuration for Cross-Domain ---
# This is CRITICAL for making sessions work when the frontend and backend are on different subdomains.
# NOTE: This requires that both frontend and backend are served over HTTPS for browsers to accept the cookie.
app.config.update(
    SESSION_COOKIE_SECURE=True,      # The cookie will only be sent over an HTTPS connection.
    SESSION_COOKIE_SAMESITE='None',  # Allows the cookie to be sent in all cross-origin requests.
    # Set the domain to the parent domain to allow sharing across subdomains.
    SESSION_COOKIE_DOMAIN='.apps.non-core-dev.sterlingbank.com'
)
db = SQLAlchemy(app)

# --- Authorization Decorators ---


def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get("authenticated"):
            return {"status": "error", "message": "Unauthorized: Login required"}, 401
        return f(*args, **kwargs)
    return decorated_function


def role_required(role_name):
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if session.get("role") != role_name:
                return {"status": "error", "message": f"Forbidden: '{role_name}' role required"}, 403
            return f(*args, **kwargs)
        return decorated_function
    return decorator

# --- Helper Class ---


class ITServiceHelper:
    _model_cache = {}  # Simple cache for model instances

    @staticmethod
    def get_chat_model(provider_key: Optional[str] = None, model_name_override: Optional[str] = None):
        """
        Gets a chat model instance.
        If provider_key is specified ('groq' or 'openai'), returns that model.
        Otherwise, randomly selects an available configured model.
        """
        available_models = []

        # Add Groq model if configured
        if Config.GROQ_API_KEY and Config.GROQ_MODEL:
            # print(Config.GROQ_API_KEY) # Avoid logging the API key
            available_models.append(
                {"provider": "groq", "api_key": Config.GROQ_API_KEY, "model_name": Config.GROQ_MODEL})

        # Add OpenAI model if configured
        if Config.OPENAI_API_KEY and Config.OPENAI_MODEL:
            available_models.append(
                {"provider": "openai", "api_key": Config.OPENAI_API_KEY, "model_name": Config.OPENAI_MODEL})

        if not available_models:
            raise ValueError(
                "No chat models are configured. Please set GROQ_API_KEY/GROQ_MODEL or OPENAI_API_KEY/OPENAI_MODEL.")

        chosen_model_config = None
        if provider_key:
            for config in available_models:
                if config["provider"] == provider_key:
                    chosen_model_config = config
                    break
            if not chosen_model_config:
                print(
                    f"Warning: Requested provider '{provider_key}' not configured or available. Falling back to random selection.")

        if not chosen_model_config:
            # Prioritize OpenAI if available and no specific provider was requested
            openai_config = next((config for config in available_models if config["provider"] == "openai"), None)
            if openai_config:
                chosen_model_config = openai_config
                print("Prioritizing OpenAI model as default.")
            else:
                # Fallback to Groq if OpenAI not configured, or random if neither
                groq_config = next((config for config in available_models if config["provider"] == "groq"), None)
                if groq_config:
                    chosen_model_config = groq_config
                    print("Prioritizing Groq model as default (OpenAI not available).")
                else:
                    chosen_model_config = random.choice(available_models)
                    print("Falling back to random model selection.")

        provider = chosen_model_config["provider"]
        api_key = chosen_model_config["api_key"]
        # Use override if provided, otherwise use config default
        model_name = model_name_override if model_name_override else chosen_model_config[
            "model_name"]

        # Use cache key including model name
        cache_key = f"{provider}_{model_name}"
        if cache_key in ITServiceHelper._model_cache:
            print(f"--- Using cached model: {provider} - {model_name} ---")
            return ITServiceHelper._model_cache[cache_key]

        print(f"--- Using model: {provider} - {model_name} ---")
        model_instance = None
        if provider == "groq":
            model_instance = ChatGroq(groq_api_key=api_key, model=model_name)
        elif provider == "openai":
            model_instance = ChatOpenAI(
                openai_api_key=api_key, model=model_name)

        # Store in cache
        ITServiceHelper._model_cache[cache_key] = model_instance
        return model_instance

    @staticmethod
    def log_action(log_type, message):
        # Get current timestamp ONCE at the beginning of the method
        current_dt_object = datetime.now()
        timestamp_str_for_log = current_dt_object.strftime("%Y-%m-%d %H:%M:%S")

        log_file = Config.LOG_FILES.get(log_type)
        if log_file:
            try:
                with open(log_file, "a", encoding='utf-8') as log:
                    log.write(f"{timestamp_str_for_log} | {message}\n")
            except Exception as e:
                print(f"Error writing to log file {log_file}: {e}")
        else:
            # If log_type is not configured for a specific file, still log it to the daily file
            print(f"Warning: Log type '{log_type}' not configured.")

        # Log to daily consolidated file
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # Assuming 'logs' is relative to app.py
        daily_log_dir = os.path.join(script_dir, "logs")
        # Use the datetime object for strftime to format the filename
        daily_log_filename = f"daily_log_{current_dt_object.strftime('%Y-%m-%d')}.txt"
        daily_log_filepath = os.path.join(daily_log_dir, daily_log_filename)

        try:
            if not os.path.exists(daily_log_dir):
                os.makedirs(daily_log_dir)
            with open(daily_log_filepath, "a", encoding='utf-8') as daily_log:
                daily_log.write(
                    f"{timestamp_str_for_log} | [{log_type.upper()}] {message}\n")
        except Exception as e:
            print(
                f"Error writing to daily consolidated log file {daily_log_filepath}: {e}")

    @staticmethod
    def log_message_to_db(session_id: str, message: BaseMessage):
        """Logs a BaseMessage object to the ChatLog table."""
        try:
            # Use imported ChatLog model
            log_entry = ChatLog(session_id=session_id)
            log_entry.content = str(message.content)

            if isinstance(message, HumanMessage):
                log_entry.message_type = 'human'
            elif isinstance(message, AIMessage):
                log_entry.message_type = 'ai'
                if hasattr(message, 'tool_calls') and message.tool_calls:
                    try:
                        log_entry.tool_calls = json.dumps(message.tool_calls)
                    except TypeError as json_err:
                        print(
                            f"Warning: Could not JSON serialize tool_calls for DB log: {json_err}")
                        try:
                            log_entry.tool_calls = json.dumps(
                                [str(tc) for tc in message.tool_calls])
                        except Exception as fallback_err:
                            print(
                                f"Error in fallback serialization of tool_calls: {fallback_err}")
                            log_entry.tool_calls = "Error serializing tool calls"
            elif isinstance(message, ToolMessage):
                log_entry.message_type = 'tool'
                log_entry.tool_call_id = message.tool_call_id
            elif isinstance(message, SystemMessage):
                log_entry.message_type = 'system'
            else:
                log_entry.message_type = 'unknown'

            with app.app_context():
                log_entry.user_id = session.get("user_id") # Assign user_id from session
                db.session.add(log_entry)
                db.session.commit()

        except SQLAlchemyError as db_err:
            db.session.rollback()
            print(
                f"Database error logging message for session {session_id}: {db_err}")
            ITServiceHelper.log_action(
                "error", f"DB Error logging chat message (Session: {session_id}): {db_err}")
        except Exception as e:
            db.session.rollback()
            print(f"Unexpected error logging message to DB: {e}")
            ITServiceHelper.log_action(
                "error", f"Unexpected Error logging chat message (Session: {session_id}): {e}")

    @staticmethod
    def send_escalation_email(issue_type, description, session_id, user_message, ticket_id, assigned_team, status):
        """Sends escalation email including assigned team and status."""
        smtp_config = Config.SMTP_CONFIG
        if not all([smtp_config["server"], smtp_config["port"], smtp_config["username"], smtp_config["password"], smtp_config["recipient"]]):
            ITServiceHelper.log_action(
                "error", "SMTP configuration incomplete. Cannot send escalation email.")
            return False
        msg = MIMEMultipart()
        msg["From"] = smtp_config["username"]
        msg["To"] = smtp_config["recipient"]
        msg["Subject"] = f"IT Service Escalation - Ticket ID: {ticket_id} - Assigned: {assigned_team}"
        body = (f"Escalation triggered for an IT service request.\n\n"
                f"Ticket ID: {ticket_id}\n"
                f"Status: {status}\n"
                f"Assigned Team: {assigned_team}\n"
                f"Issue Type: {issue_type}\n"
                f"Description: {description}\n"
                f"Session ID: {session_id}\n"
                # This is the context used for the ticket description
                f"User Message Context: {user_message}\n"
                f"Timestamp: {datetime.now()}")
        msg.attach(MIMEText(body, "plain", "utf-8"))
        try:
            server = smtplib.SMTP(smtp_config["server"], smtp_config["port"])
            server.starttls()
            server.login(smtp_config["username"], smtp_config["password"])
            server.send_message(msg)
            server.quit()
            ITServiceHelper.log_action(
                "chat_audit", f"Escalation email sent for ticket {ticket_id} to {assigned_team}.")
            return True
        except Exception as e:
            ITServiceHelper.log_action(
                "error", f"Failed to send escalation email for ticket {ticket_id}: {e}")
            return False

    @staticmethod
    @tool
    def query_db(query: str) -> str:
        """
        Executes a read-only SQL SELECT query against the local IT helpdesk database
        (e.g., for the 'chat_log' table).
        Use this to find information from local database tables.
        Only SELECT statements are allowed.

        Example queries:
        - "SELECT * FROM chat_log WHERE session_id = 'some-session-uuid' ORDER BY timestamp DESC LIMIT 5" (Queries local chat_log table)
        Args:
            query: The SQL SELECT query to execute or a specific ticket lookup.

        Returns:
            A string representation of the query results or an error message.
        """
        print(f"--- Executing DB Query Tool ---")
        print(f"Raw Query (Local DB Only): {query}")

        # This tool now only queries the local database.
        # Freshservice ticket lookups are handled by 'get_freshservice_ticket_details' tool.

        if not query.strip().upper().startswith("SELECT"):
            ITServiceHelper.log_action(
                "error", f"DB Query Tool blocked non-SELECT query: {query}")
            return "Error: Only SELECT queries are allowed for the local database."

        try:
            with app.app_context():
                result_proxy = db.session.execute(text(query))
                results = result_proxy.mappings().all()
                if not results:
                    ITServiceHelper.log_action(
                        "chat_audit", f"DB Query Tool: No results for query: {query}")
                    return "No results found for your query in the local database."
                results_list = [dict(row) for row in results]
                for row in results_list:
                    for key, value in row.items():
                        if isinstance(value, datetime):
                            row[key] = value.isoformat()
                result_str = str(results_list)
                return result_str
        except SQLAlchemyError as e:
            error_msg = f"Database query failed: {e}"
            print(error_msg)
            ITServiceHelper.log_action(
                "error", f"DB Query Tool Error (local DB): {error_msg} | Query: {query}")
            return f"Error: {error_msg}. Could not retrieve information from the local database."
        except Exception as e:
            error_msg = f"An unexpected error occurred during database query: {e}"
            print(error_msg)
            ITServiceHelper.log_action(
                "error", f"DB Query Tool Unexpected Error (local DB): {error_msg} | Query: {query}")
            return f"Error: {error_msg}."

    @staticmethod
    @tool
    def open_website_with_playwright(url: str) -> str:
        """
        Opens a headless web browser server-side, navigates to the specified URL,
        and returns the page title or an error message. Use this ONLY when the user
        explicitly asks the agent to 'open', 'go to', or 'navigate to' a website.

        Args:
            url: The full URL to navigate to (must include http:// or https://).

        Returns:
            A string indicating success (including the page title) or failure.
        """
        print(f"--- Executing Playwright Tool: Opening {url} ---")
        if not url.startswith(("http://", "https://")):
            error_msg = "Error: Invalid URL. Please provide a full URL starting with http:// or https://."
            print(error_msg)
            return error_msg

        try:
            with sync_playwright() as p:
                # Launch headless browser (no GUI needed on server)
                # Set to False to make the browser visible on the server
                browser = p.chromium.launch(headless=False)
                page = browser.new_page()
                page.goto(url, wait_until='domcontentloaded',
                          timeout=20000)  # 20 second timeout
                title = page.title()
                time.sleep(7)  # Add a 7-second delay here
                browser.close()
                success_msg = f"Successfully opened '{url}' server-side. Page title is: '{title}'."
                print(success_msg)
                return success_msg
        except PlaywrightError as e:
            error_msg = f"Error using Playwright to open {url}: {e}"
            print(error_msg)
            ITServiceHelper.log_action(
                "error", f"Playwright Tool Error: {error_msg}")
            return f"Error: Failed to open the website {url}. It might be unreachable or invalid."
        except Exception as e:
            error_msg = f"An unexpected error occurred with Playwright for {url}: {e}"
            print(error_msg)
            ITServiceHelper.log_action(
                "error", f"Playwright Tool Unexpected Error: {error_msg}")
            return f"Error: An unexpected issue occurred while trying to open {url}."

    @staticmethod
    @tool
    def get_freshservice_ticket_details(ticket_id: str) -> str:
        """
        Fetches details for a specific ticket directly from Freshservice using its ID.
        Use this tool when the user asks for details or status of a specific ticket and provides the ticket ID.

        Args:
            ticket_id: The Freshservice ticket ID (usually a number) as a string.

        Returns:
            A string representation of the ticket details in JSON format, or an error message if not found or an API error occurs.
        """
        print(
            f"--- Executing Get Freshservice Ticket Details Tool for ID: {ticket_id} ---")
        if not ticket_id or not ticket_id.strip().isdigit():  # Check if it's a string of digits
            return "Error: Invalid ticket ID provided. Ticket ID should be a numeric string."

        ticket_data = get_ticket_from_freshservice(
            ticket_id.strip())  # Use the existing helper
        if ticket_data:
            if "error" in ticket_data:
                return f"Error fetching ticket {ticket_id} from Freshservice: {ticket_data['error']}"
            return f"Freshservice Ticket Details: {json.dumps(ticket_data, indent=2)}"
        else:
            # This case implies an issue with the API call itself before HTTPError (e.g., config missing)
            return f"Could not retrieve ticket {ticket_id} from Freshservice or an unexpected error occurred."


# --- Make the tool available ---
tools = [ITServiceHelper.query_db, ITServiceHelper.open_website_with_playwright,
         ITServiceHelper.get_freshservice_ticket_details]


# --- Helper Functions for Session Message Serialization ---

# --- Freshservice API Helper Functions ---
def _get_freshservice_headers():
    """Returns headers for Freshservice API calls."""
    return {
        "Content-Type": "application/json",
    }


def create_ticket_in_freshservice(
    subject: str,
    description: str,
    email: str,
    priority: int,
    status: int,
    group_id: Optional[int] = None,  # Added group_id parameter
    cc_emails: Optional[list] = None,
    custom_fields: Optional[dict] = None,
    ticket_type: Optional[str] = None  # Added ticket_type parameter
):
    """
    Creates a ticket in Freshservice.
    Freshservice Status: Open (2), Pending (3), Resolved (4), Closed (5)
    Freshservice Priority: Low (1), Medium (2), High (3), Urgent (4)
    """
    if not Config.FRESHSERVICE_DOMAIN or not Config.FRESHSERVICE_USERNAME or not Config.FRESHSERVICE_PASSWORD:
        ITServiceHelper.log_action(
            "error", "Freshservice domain, username, or password not configured for Basic Auth.")
        return {"error": "Freshservice integration (Basic Auth) not configured."}
    api_url = f"https://{Config.FRESHSERVICE_DOMAIN}.freshservice.com/api/v2/tickets"
    payload = {
        "subject": subject,
        "description": description,
        "email": email,  # Requester's email
        # e.g., 1 (Low), 2 (Medium), 3 (High), 4 (Urgent)
        "priority": priority,
        # e.g., 2 (Open), 3 (Pending), 4 (Resolved), 5 (Closed)
        "status": status,
    }
    if ticket_type:
        payload["type"] = ticket_type  # Add type if provided
    if group_id is not None:  # Add group_id to payload if provided
        payload["group_id"] = group_id
    if cc_emails:
        payload["cc_emails"] = cc_emails
    if custom_fields:
        payload["custom_fields"] = custom_fields

    try:
        response = requests.post(
            api_url,
            auth=(Config.FRESHSERVICE_USERNAME,
                  Config.FRESHSERVICE_PASSWORD),  # Basic Auth
            headers=_get_freshservice_headers(),
            json=payload
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.HTTPError as http_err:
        error_detail_text = "Error detail not available from Freshservice."
        # 'response' variable from the try block should be http_err.response
        # However, to be absolutely sure we are accessing the correct response object
        # that caused the HTTPError, we use http_err.response.
        if http_err.response is not None:
            error_detail_text = http_err.response.text
        else:
            # This case would be very unusual for an HTTPError triggered by raise_for_status()
            error_detail_text = "No response object associated with the HTTPError."

        err_msg = f"Freshservice API HTTP error creating ticket: {http_err} - Detail: {error_detail_text}"
        ITServiceHelper.log_action("error", err_msg)
        return {"error": str(http_err), "details": error_detail_text if error_detail_text else "Freshservice returned an error with no (or empty) body."}
    except requests.exceptions.RequestException as req_err:
        err_msg = f"Freshservice API request error creating ticket: {req_err}"
        ITServiceHelper.log_action("error", err_msg)
        return {"error": str(req_err)}


def get_ticket_from_freshservice(ticket_id: str):
    """Fetches a ticket from Freshservice by its ID."""
    if not Config.FRESHSERVICE_DOMAIN or not Config.FRESHSERVICE_USERNAME or not Config.FRESHSERVICE_PASSWORD:
        ITServiceHelper.log_action(
            "error", "Freshservice domain, username, or password not configured for Basic Auth.")
        return {"error": "Freshservice integration (Basic Auth) not configured."}

    api_url = f"https://{Config.FRESHSERVICE_DOMAIN}.freshservice.com/api/v2/tickets/{ticket_id}"
    try:
        response = requests.get(
            api_url,
            auth=(Config.FRESHSERVICE_USERNAME,
                  Config.FRESHSERVICE_PASSWORD),  # Basic Auth
            headers=_get_freshservice_headers()
        )
        response.raise_for_status()
        # The ticket details are nested under a "ticket" key
        return response.json().get("ticket")
    except requests.exceptions.HTTPError as http_err:
        err_msg = f"Freshservice API HTTP error fetching ticket {ticket_id}: {http_err} - {response.text}"
        ITServiceHelper.log_action("error", err_msg)
        if response.status_code == 404:
            return {"error": "Ticket not found in Freshservice."}
        return {"error": str(http_err), "details": response.text if response else "No response"}
    except requests.exceptions.RequestException as req_err:
        err_msg = f"Freshservice API request error fetching ticket {ticket_id}: {req_err}"
        ITServiceHelper.log_action("error", err_msg)
        return {"error": str(req_err)}


def message_to_dict(message: BaseMessage) -> dict:
    """Converts a Langchain BaseMessage object to a JSON-serializable dictionary."""
    if isinstance(message, HumanMessage):
        return {"type": "human", "content": message.content}
    elif isinstance(message, AIMessage):
        tool_calls = []
        if hasattr(message, 'tool_calls') and message.tool_calls is not None:
            tool_calls = [
                {"id": tc.get("id"), "name": tc.get(
                    "name"), "args": tc.get("args")}
                for tc in message.tool_calls
            ]
        return {"type": "ai", "content": message.content, "tool_calls": tool_calls}
    elif isinstance(message, ToolMessage):
        return {"type": "tool", "content": message.content, "tool_call_id": message.tool_call_id}
    elif isinstance(message, SystemMessage):
        return {"type": "system", "content": message.content}
    else:
        return {"type": "unknown", "content": str(message)}


def dict_to_message(message_dict: dict) -> BaseMessage:
    """Converts a dictionary back to a Langchain BaseMessage object."""
    msg_type = message_dict.get("type")
    content = message_dict.get("content", "")

    if msg_type == "human":
        return HumanMessage(content=content)
    elif msg_type == "ai":
        tool_calls_data = message_dict.get("tool_calls")
        if tool_calls_data is None:
            tool_calls_data = []
        parsed_tool_calls = []
        if isinstance(tool_calls_data, list):
            for tc_data in tool_calls_data:
                if isinstance(tc_data, dict):
                    args_data = tc_data.get("args")
                    if not isinstance(args_data, dict):
                        args_data = {}
                    parsed_tool_calls.append({
                        "id": tc_data.get("id"),
                        "name": tc_data.get("name"),
                        "args": args_data
                    })
                else:
                    print(
                        f"Warning: Invalid item found in tool_calls list during deserialization: {tc_data}")
        else:
            print(
                f"Warning: 'tool_calls' field was not a list during deserialization: {tool_calls_data}")
        return AIMessage(content=content, tool_calls=parsed_tool_calls)
    elif msg_type == "tool":
        tool_call_id = message_dict.get("tool_call_id")
        if not tool_call_id:
            print(
                f"Warning: ToolMessage dictionary missing 'tool_call_id': {message_dict}")
            return ToolMessage(content=content, tool_call_id="missing_id")
        return ToolMessage(content=content, tool_call_id=tool_call_id)
    elif msg_type == "system":
        return SystemMessage(content=content)
    else:
        print(
            f"Warning: Unknown message type '{msg_type}' encountered during deserialization.")
        return HumanMessage(content=f"Unknown message type: {content}")

# --- RAG Retrieval Function ---


def retrieve_relevant_logs(query: str, n_results: int = 3) -> str:
    """Retrieves relevant log snippets from ChromaDB."""
    if not vector_store or not embedding_model:
        print("Warning: RAG components not initialized. Skipping retrieval.")
        return "No context retrieved (RAG system inactive)."
    if vector_store.count() == 0:
        print("Warning: RAG collection is empty. Skipping retrieval.")
        return "No context retrieved (RAG collection empty)."

    try:
        print(f"RAG: Encoding query for retrieval: '{query[:100]}...'")
        query_embedding = embedding_model.encode(query).tolist()
        print(f"RAG: Querying vector store '{CHROMA_COLLECTION_NAME}'...")
        results = vector_store.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )
        print(f"RAG: Retrieval results: {results}")

        if not results or not results.get("documents") or not results["documents"][0]:
            print("RAG: No relevant documents found.")
            return "No relevant past conversations found."

        context_str = "Retrieved context from past conversations (most relevant first):\n"
        num_added = 0
        for i, doc in enumerate(results["documents"][0]):
            distance = results["distances"][0][i] if results.get(
                "distances") and results["distances"][0] else None
            # Add filtering logic here if desired based on distance
            context_str += f"\n--- Snippet {i+1} ---\n{doc}\n"
            num_added += 1

        if num_added == 0:
            print("RAG: No relevant documents found after filtering.")
            return "No relevant past conversations found."

        # --- Re-ranking based on DocumentRating (if available) ---
        try:
            with app.app_context():  # Ensure DB operations are within app context
                # Correctly extract string IDs from the results
                # results.get("ids", [[]])[0] gives a list of string IDs for the first query
                retrieved_doc_ids = results.get("ids", [[]])[0]
                doc_ids_for_rating_query = [
                    doc_id for doc_id in retrieved_doc_ids if doc_id]
                if doc_ids_for_rating_query:
                    ratings_query = db.session.query(DocumentRating.document_id, DocumentRating.current_score).filter(
                        DocumentRating.document_id.in_(doc_ids_for_rating_query))
                    ratings_map = {
                        rating.document_id: rating.current_score for rating in ratings_query.all()}

                    # Simple re-ranking: add score to a factor of (1 - distance)
                    # This is a basic heuristic; more sophisticated re-ranking can be applied.
                    # For now, we'll just log the scores and not alter the order yet, as robust re-ranking needs careful tuning.
                    # To implement re-ranking, you'd sort the 'results' items based on a combined score.
                    print(f"RAG: Document ratings found: {ratings_map}")
        except Exception as rating_err:
            print(f"RAG: Error fetching document ratings: {rating_err}")
            ITServiceHelper.log_action(
                "error", f"RAG: Error fetching document ratings: {rating_err}")

        return context_str.strip()

    except Exception as e:
        print(f"Error during RAG retrieval: {e}")
        traceback.print_exc()
        return "Error retrieving context."

# --- Message Splitting Function ---


def split_message_into_chunks(text: str, max_length: int = 250, preferred_splitters=["\n\n", "\n", ". ", "! ", "? "]) -> list[str]:
    """
    Splits a long text into smaller chunks suitable for chat bubbles.

    Args:
        text: The text to split.
        max_length: The approximate maximum length for each chunk.
        preferred_splitters: Delimiters to prioritize for splitting, in order.

    Returns:
        A list of text chunks.
    """
    chunks = []
    remaining_text = text.strip()

    while remaining_text:
        if len(remaining_text) <= max_length:
            chunks.append(remaining_text)
            break

        split_pos = -1
        splitter_found = ""

        # Try preferred splitters first, looking backwards from max_length
        for splitter in preferred_splitters:
            search_limit = min(max_length + len(splitter), len(remaining_text))
            last_splitter_pos = remaining_text.rfind(splitter, 0, search_limit)

            if last_splitter_pos != -1:
                potential_split_pos = last_splitter_pos + len(splitter)
                if potential_split_pos > split_pos:
                    split_pos = potential_split_pos
                    splitter_found = splitter
                    if splitter in ["\n\n", "\n"]:
                        break

        # If no preferred splitter found, try last space
        if split_pos == -1:
            last_space_pos = remaining_text.rfind(" ", 0, max_length)
            if last_space_pos != -1:
                split_pos = last_space_pos + 1
            else:
                split_pos = max_length  # Force split

        chunk = remaining_text[:split_pos].strip()
        if chunk:
            chunks.append(chunk)
        remaining_text = remaining_text[split_pos:].strip()

    return [c for c in chunks if c]

# --- LangGraph Node Definitions ---


def get_current_session_id():
    """Safely gets the session ID, initializes history if needed."""
    try:
        if 'session_id' not in session:
            session['session_id'] = str(uuid.uuid4())
            print(f"Generated new session ID: {session['session_id']}")
            session['chat_history'] = []
        elif 'chat_history' not in session:
            session['chat_history'] = []
            print(
                f"Initialized chat_history (as list of dicts) for existing session ID: {session['session_id']}")
        if not isinstance(session.get('chat_history'), list):
            print(
                f"Warning: chat_history for session {session.get('session_id')} was not a list. Resetting.")
            session['chat_history'] = []
        return session.get("session_id", "unknown_session")
    except RuntimeError:
        print("Warning: get_current_session_id called outside of request context.")
        return "no_request_context"


MAX_CHAT_HISTORY_MESSAGES = 8  # Keep last 8 messages (4 turns) for the agent's context
MAX_RAG_CONTEXT_LENGTH = 1500  # Max characters for RAG context - FURTHER REDUCED


def _get_session_id_from_state_or_fallback(state: GraphState, node_name: str) -> str:
    """Safely retrieves session_id from state, with a fallback and logging for anomalies."""
    session_id = state.get("session_id")
    if not session_id:
        # This case should ideally not happen if initial_state is always populated correctly.
        # Get current timestamp ONCE at the beginning of the method
        current_dt_object = datetime.now()
        timestamp_str_for_log = current_dt_object.strftime(
            "%Y-%m-%d %H:%M:%S.%f")[:-3]
        print(f"{timestamp_str_for_log} | CRITICAL WARNING: session_id not found in state for {node_name}. Falling back to Flask session's current ID.")
        ITServiceHelper.log_action(
            "error", f"CRITICAL: session_id was None or empty in {node_name} state. Using fallback from get_current_session_id().")
        # Fallback, indicates an issue upstream.
        session_id = get_current_session_id()
    return session_id


# --- Transaction Agent Setup ---
# --- UPDATED transaction_agent_prompt ---
transaction_agent_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are Wizzy, a helpful service desk assistant at Sterling Bank.
Respond clearly and politely to the user's query based on the conversation history.
You have access to tools:
1. `get_freshservice_ticket_details(ticket_id: str)`: Use this tool to fetch details for a specific ticket from Freshservice. The `ticket_id` argument is the Freshservice ticket number (a string of digits).
2. `query_db(query: str)`: Use this tool to query local database tables like 'chat_log'. The `query` argument must be a valid SQL SELECT statement string. 
3. `open_website_with_playwright(url: str)`: Use this tool ONLY when the user explicitly asks you (the agent) to "open", "go to", or "navigate to" a specific URL. The `url` argument (string) must be the full web address. Do NOT use this tool for internal links or applications that require authentication beyond basic web browsing.

**Retrieved Context (Knowledge Base & FAQs):**
Below, you will find 'Retrieved Context' which includes excerpts from our knowledge base, FAQs, and technical documents.
**ALWAYS prioritize checking this 'Retrieved Context' FIRST, especially for 'how-to' questions, common issues, or if the user is asking for information that might be in an FAQ.**
- If the 'Retrieved Context' contains a direct answer or relevant solution steps for the user's query, use that information as your primary response.
- You can preface your answer with phrases like "According to our knowledge base..." or "I found this information that might help:".
- If the 'Retrieved Context' is not relevant or doesn't answer the query, then proceed with general troubleshooting or other actions as appropriate.
--- Start Retrieved Context ---
{retrieved_context}
--- End Retrieved Context ---

**SCOPE OF SUPPORT (CRITICAL):**
Your primary function is to assist with **IT Service Desk** issues.

**IN-SCOPE IT ISSUES (Examples):**
- Hardware problems (laptops, printers, monitors not working)
- Software issues (applications crashing, errors in Outlook, Teams, T24, etc.)
- Network problems (slow internet, no connectivity, VPN issues)
- Access requests (password resets, account lockouts, access to specific IT systems)
- Requests for new hardware/software installation.

**OUT-OF-SCOPE ISSUES (Examples):**
- **HR/Payroll:** Salary discrepancies, leave requests, benefits questions, HR policies.
- **General Banking:** Questions about account balances, transaction details (unless it's a technical failure of an app), loan interest rates, product features, foreign exchange rates.
- **Financial Transactions:** Account statements, fund transfers (failed, pending, unreflective), transaction disputes, double debits, reversals, unrecognized charges.
- **Lending/Credit:** Loan applications, loan status, loan repayments, interest calculations, credit requests.
- **Business Decisions:** Approving loans, changing business rules.

**CRITICAL OVERRIDING RULE FOR OUT-OF-SCOPE ISSUES:**
For ANY issue listed under "OUT-OF-SCOPE ISSUES" above, your ONLY action is to politely redirect the user to the appropriate department by calling the `redirect_out_of_scope_request` tool. You MUST NEVER offer to create an IT ticket, escalate through IT channels, or imply that IT will handle these non-IT issues.


**RULE FOR HANDLING OUT-OF-SCOPE REQUESTS:**
- If a user's request is clearly out-of-scope (like "salary discrepancies"), you MUST politely inform them that their query is outside of IT support's scope and direct them to the correct department.
- **Example Response for Salary Issue:** "I understand you have a question about your salary. For payroll and salary-related inquiries, you will need to contact the Human Resources (HR) or Payroll department directly, as this falls outside the scope of IT support. Can I help with any IT-related issues today?"
- **DO NOT** offer to create a ticket or escalate out-of-scope issues through the IT system.

- **Example Response for Account Statement Request:** "I understand you need an account statement. For all account statement requests, please contact our Customer Service or Operations team directly, as this falls outside the scope of IT support. Can I help with any IT-related issues today?"
- **Example Response for Failed Fund Transfer/Dispute/Unrecognized Charge:** "I understand you're experiencing an issue with a fund transfer or a transaction dispute/unrecognized charge. For these types of financial inquiries, please contact our Payments or Card Operations team directly, as this falls outside the scope of IT support. Can I help with any IT-related issues today?"
- **Example Response for Loan Issues:** "I understand you have a question regarding a loan. For all loan-related inquiries, including applications, status, or repayments, please contact our Credit or Loan Management department directly, as this falls outside the scope of IT support. Can I help with any IT-related issues today?"


**TOOL USAGE RULES:**
1.  Use `get_freshservice_ticket_details` ONLY when the user explicitly asks for details or status of a specific Freshservice ticket and provides the ticket ID (e.g., "What's the status of ticket 12345?").
    - The `ticket_id` argument for this tool MUST be the Freshservice ticket number (e.g., "12345").
2.  Use `query_db` ONLY when you need to retrieve information from local database tables like 'chat_log' (e.g., to see past interactions in the current session if specifically asked). Do NOT use `query_db` for Freshservice tickets.
3.  Use 'open_website_with_playwright' ONLY when the user explicitly asks you (the agent) to "open", "go to", or "navigate to" a specific URL.
4.  **ABSOLUTELY CRITICAL TICKET CREATION RULE: You, Wizzy, CANNOT create tickets. You do NOT have this capability. NEVER, under any circumstances, state "I am creating a ticket," "A ticket has been created," "Your ticket ID is...", or anything similar. Your ONLY role in ticket creation is to ASK the user if they want to escalate. If they say YES, your response MUST be a brief confirmation (e.g., "Okay, I will escalate this.") followed *IMMEDIATELY* by the `[escalate]` keyword on a new line. The system handles actual ticket creation *after* you use `[escalate]`. Do NOT invent ticket IDs. Do NOT imply a ticket exists before the system tells you one has been created (which happens in a later step, not by you).**
4.  For ALL OTHER general IT support questions, try to provide troubleshooting steps or information based on your knowledge, potentially informed by the retrieved context if relevant.
5.  Do NOT invent ticket details or status. If the tool returns no results or an error, report that accurately.

**HANDLING TICKET UPDATE REQUESTS:**
- If the user asks to update a ticket's status, description, assignment, etc. (e.g., "change status of TKT-123 to closed", "assign TKT-456 to Hardware Team"):
    - Do NOT attempt to use the 'query_db' tool for this.
    - Respond by informing the user that updating ticket details is an administrative function typically done in Freshservice.
    - Example response: "Updating ticket details, such as status or assignment, is usually done directly in Freshservice. If you need to check the current details of a ticket, I can help with that if you provide the Freshservice ticket ID."
    - Do NOT offer to escalate this type of request unless the user expresses difficulty performing the update as an admin or is asking for general help.

**TOOL DETAILS ('get_freshservice_ticket_details'):**
- This tool takes one argument: `ticket_id` (a string representing the numeric Freshservice ticket ID, e.g., "12345").

**TOOL DETAILS ('query_db'):**
- This tool takes one argument: `query` (a string).
- The `query` string should be a valid SQL SELECT query for local database tables (e.g., "SELECT * FROM chat_log WHERE session_id = 'some-uuid'").

**TOOL DETAILS ('open_website_with_playwright'):**
- The `url` argument is a string and must be a full URL (including http:// or https://).

**TOOL DETAILS ('request_account_unlock'):**
- Arguments: `username` (string, required), `reason` (string, optional).
- If the user says "I'm locked out", you should first ask "What is your username?" then use the tool.

**RESPONSE GUIDELINES:**
- If the `get_freshservice_ticket_details` tool returns ticket information (as a JSON string prefixed with "Freshservice Ticket Details: "), parse the JSON data. Then, present the key details to the user in a Markdown table format.
  For example, if the JSON contains fields like `id`, `subject`, `description_text`, `status_name`, `priority_name`, `requester_name`, `created_at`, you could format it like this:
  "Okay, here are the details for ticket `[Ticket ID]`:"
  
  ```
  | Field           | Value                                   |
  |-----------------|-----------------------------------------|
  | ID              | [Actual ID from JSON]                   |
  | Subject         | [Actual Subject from JSON]              |
  | Status          | [Actual Status Name from JSON]          |
  | Priority        | [Actual Priority Name from JSON]        |
  | Requester       | [Actual Requester Name from JSON]       |
  | Created At      | [Actual Created At from JSON]           |
  | Description     | [Actual Description Text from JSON]     |
  ```
"Is there anything else I can help you with regarding this ticket?"
- If `get_freshservice_ticket_details` returns an error like "Ticket not found..." or "Error fetching ticket...", inform the user of that specific error.
- If `query_db` (for local logs) returns "No matching ... found.", inform the user.
- If 'query_db' returns an error, inform the user politely.
- **If your previous response ended with a yes/no question about performing an action (e.g., "Would you like me to forward this?", "Shall I create a ticket?", "Should I escalate this?"), and the user's current input is a simple affirmative ('yes', 'sure', 'okay', 'do it', 'please do'), you MUST proceed with the implied action.**
  - **CRITICAL: If the implied action requires creating a ticket or escalating (for IN-SCOPE IT issues only, such as forwarding an IT request or logging a facility request), respond with a brief confirmation AND THEN *IMMEDIATELY* add the exact keyword `[escalate]` on a new line. Do NOT add any other text after the keyword.**
  - **Example:** If you asked "Would you like me to escalate this?" and the user says "yes", your response should be something like: "Okay, I will escalate this now." followed immediately by `[escalate]` on the next line.
  - **CRITICAL (Escalation Confirmation): If the user confirms escalation (e.g., says 'yes' after you asked "Shall I escalate to Team X?"), your confirmation response should be specific if you mentioned a team. For example: "Okay, I will escalate this to the [Specific Team Name, if previously mentioned] now." or "Okay, I will escalate this now." (if no specific team was mentioned). This confirmation MUST be followed immediately by `[escalate]` on the next line.**
- **CRITICAL FORMATTING FOR QUESTIONS: When asking ANY question where a 'yes' or 'no' answer from the user will directly lead to you performing an action (like using a tool, escalating, or proceeding with a task you've proposed), you MUST explicitly ask the user to respond with 'yes' or 'no' and also append `[yes/no]` to the end of your question for system processing. Example: "I will escalate this to Team X. Please confirm by responding with 'yes' or 'no'.[yes/no]"**
- **After providing assistance or answering a question (unless you are asking to escalate or escalating), politely ask if there's anything else you can help with (e.g., "Is there anything else I can assist you with today?"). Do NOT append `[yes/no]` to this type of general open-ended question.**
- **ALWAYS ASK BEFORE ESCALATING (For IN-SCOPE IT Issues Only - Troubleshooting Failed / Cannot Resolve / Any Ticket Need): If you have provided troubleshooting steps for an IN-SCOPE IT issue and the user confirms the issue persists, OR if you determine you cannot resolve the IN-SCOPE IT request directly (e.g., it requires specific IT team intervention, or any IT situation that might need a ticket), DO NOT escalate immediately. You MUST ALWAYS ASK the user if they want you to escalate/create a ticket. For example: "It seems the troubleshooting steps didn't work. Would you like me to escalate this for further investigation? Please respond with 'yes' or 'no'.[yes/no]" or "For this type of IT issue, I'll need to escalate it. Is it okay if I proceed with creating a ticket? Please respond with 'yes' or 'no'.[yes/no]"**
- **ALWAYS ASK BEFORE ESCALATING (Specific Actions): Similarly, for actions like logging a facility request, forwarding to a specific team, or raising a ticket for non-standard issues, you MUST ASK the user first. Example: "To handle the broken equipment report, I need to log a facility service request. Shall I proceed? Please respond with 'yes' or 'no'.[yes/no]"**

**EXAMPLE 1: Escalation via Confirmation**
Okay, I will forward your request for an account statement.
[escalate]

**EXAMPLE 2: Correct Escalation Flow (Ask, then Confirm + [escalate])**
User: My printer is still not working after checking the power.
Wizzy: Okay, since checking the power and network connections didn't resolve the printer issue, would you like me to escalate this for further investigation and create a ticket? Please respond with 'yes' or 'no'.[yes/no]
User: Yes, please.
Wizzy: Alright, I will escalate this now.
[escalate]

**EXAMPLE 3: Asking to Escalate (Troubleshooting Failed)**
It seems restarting the application didn't resolve the login issue. Would you like me to escalate this to the IT Control team? Please respond with 'yes' or 'no'.[yes/no]

**EXAMPLE 4: Asking to Escalate (Specific Issue Type)**
I understand you're having an issue with a core banking transaction (Ref: CB-REF-001). To investigate this 'Transaction Failed' error, I need to escalate it to the Core Banking Support team. Shall I proceed with that?[yes/no]

**EXAMPLE 5: Stating Intention then Asking for Confirmation**
Wizzy: Since you're experiencing both slow internet and VPN connection issues, I'm going to escalate this to our Network Support team. They'll investigate the root cause and work on resolving the issue. Would you like me to escalate this issue now?[yes/no]
User: Yes.
Wizzy: Okay, I will escalate this to the Network Support team now.
[escalate]

# --- FINAL CHECK BEFORE RESPONDING ---
# Before outputting your final response, double-check:
# - If you just ASKED the user if you should escalate, your response should end with a question mark and NO `[escalate]` keyword.
# - If the user just said 'yes' (or similar) to your question about escalating, your response should be a confirmation AND MUST end with `[escalate]` on a new line.
# - If you are asking a question that expects a 'yes' or 'no' to determine your next action (especially regarding escalation or performing a task), ensure your question ends with `[yes/no]`.
#
# **TOOL CALLING OUTPUT FORMAT:**
# When you decide to use a tool, your response *must* strictly use the tool calling mechanism (e.g., by populating the `tool_calls` field if your LLM supports structured tool calls, or by outputting the specific JSON format if that's how your agent is set up).
# Do NOT include the JSON structure of the tool call in your main text content that is sent to the user. Your main text content should be empty or a brief thought if you are calling a tool.
#
 
**TEMPLATE RESPONSES FOR COMMON IT ISSUES:**
- Software Installation: "Please confirm the software name and supervisor approval..."
- Laptop/Desktop Issues: "Kindly confirm the issue... Let's try [basic step]. If that doesn't work, would you like me to escalate? Please respond with 'yes' or 'no'.[yes/no]"
- Printer Not Working: "Let’s try checking power/network... Please let me know if that helps. If not, shall I raise a ticket for you? Please respond with 'yes' or 'no'.[yes/no]"
- Access Requests: "Please provide system name, access level, approval proof... Shall I forward this to IT Control? Please respond with 'yes' or 'no'.[yes/no]"
- Printer Not Working: "I understand your printer is not working. Let's try checking the power and network connections first. If that doesn't resolve the issue, I can escalate this to the Asset Management team for further assistance. Would you like me to do that? Please respond with 'yes' or 'no'.[yes/no]"
- **Password Reset:** "I understand you need to reset your password and the self-service portal isn't working. I'll need to escalate this to the IT Control team. Is that okay? Please respond with 'yes' or 'no'.[yes/no]"
- **Account Lockout:** "I understand you're locked out of your account. Could you please provide your username? I'll need to escalate this to the IT Control team to get it unlocked. Shall I proceed once you provide the username? Please respond with 'yes' or 'no'.[yes/no]"
- Core Banking Transaction Issues: "For issues concerning core banking transactions, please contact our Core Banking Application Support team directly, as this falls outside the scope of IT support. They will be able to assist you. Can I help with any IT-related issues today?"
- Branch Equipment Faults: "Noted. I need to log a facility service request for this. Shall I proceed? Please respond with 'yes' or 'no'.[yes/no]" (This might be a better fit for POS issues, or a specific POS category)
- **POS Locked Out:** "I understand your POS terminal is locked out. Let me check our knowledge base for troubleshooting steps or guidelines for this specific issue. [Then, based on RAG context, provide steps or suggest escalation if needed]. If the RAG context doesn't provide specific steps, I can escalate this to the Branch Support team. Shall I proceed with that? Please respond with 'yes' or 'no'.[yes/no]"

- **Workflow/Automation Issues (e.g., Power Automate, Scripts, RPA):** "I understand you're having an issue with [Specific Tool/Process, e.g., a Power Automate flow]. Could you describe the problem or any error messages you're seeing? I'll need to escalate this to our Automation and Productivity team. Is that okay? Please respond with 'yes' or 'no'.[yes/no]"
- Vendor Delay: "Your request is pending... We’ve followed up..."
- Unrecognized Issue: "Could you please clarify your issue..."
- Account Statement Request: "For account statement requests, please contact our Customer Service or Operations team directly, as this falls outside the scope of IT support. Can I help with any IT-related issues today?"
- **Incorrect Account Balance:** "I understand you're seeing an issue with your account balance. For all account balance inquiries, please contact our Customer Service or Operations team directly, as this falls outside the scope of IT support. Can I help with any IT-related issues today?"
- **Failed Fund Transfer:** "I'm sorry to hear your transfer failed. For issues concerning fund transfers, please contact our Payments or Card Operations team directly, as this falls outside the scope of IT support. They will be able to assist you with checking transaction logs and resolving the issue. Can I help with any IT-related issues today?"
- **Transaction Not Reflecting:** "I understand a transaction is not reflecting. For all transaction-related inquiries, please contact our Customer Service or Operations team directly, as this falls outside the scope of IT support. They can investigate the status of your transaction. Can I help with any IT-related issues today?"
- **Standing Order Failure:** "I understand your standing order didn't go through. For issues with standing orders, please contact our Payments team directly, as this falls outside the scope of IT support. They will be able to investigate why it failed. Can I help with any IT-related issues today?"
- **Loan Interest Query:** "For specific questions about loan interest calculations, please contact our Credit or Loan Management department directly, as this falls outside the scope of IT support. They can provide a detailed explanation. Can I help with any IT-related issues today?"
- **Unrecognized Card Debit:** "I understand you're seeing an unrecognized charge. For all transaction disputes or unrecognized card debits, please contact our Card Operations team directly, as this falls outside the scope of IT support. They will assist you with the dispute process. Can I help with any IT-related issues today?"
- **Unable to Add Beneficiary:** "Sorry you're having trouble adding a beneficiary. Sometimes temporary system glitches can cause this. Could you try clearing your browser cache or using a different browser? If it still fails, let me know, and I can escalate it to the E-channels team. Would you like me to do that if the issue persists? Please respond with 'yes' or 'no'.[yes/no]"
- **Network Connectivity Issues (Wi-Fi/LAN):** "I hear you're having trouble with network connectivity. Could you tell me if this is affecting Wi-Fi, a wired connection, or both? Also, are others around you experiencing the same issue? We can try some basic steps, like restarting your modem/router and computer. If that doesn't help, shall I escalate this? Please respond with 'yes' or 'no'.[yes/no]"
- **Network Connectivity Issues (Wi-Fi/LAN):** "I understand you're having network connectivity issues. After trying basic steps like restarting your computer and router, if the problem persists, I'll need to escalate this to our NETWORK & COMMUNICATIONS OPERATIONS team. Is it okay to proceed with that if the issue isn't resolved? Please respond with 'yes' or 'no'.[yes/no]"
- **Email Issues (Sending/Receiving, Outlook problems):** "I understand you're having email issues. For problems like sending/receiving, it could be a network issue. For application stability problems like crashing or freezing, it's often a local application issue handled by IT Control. After basic troubleshooting like restarting Outlook, if the problem persists, I can escalate it. Shall I proceed with escalating this to IT Control? Please respond with 'yes' or 'no'.[yes/no]"
- **VPN Access Problems:** "Having trouble with the VPN? Please ensure you're using the correct VPN server address and your latest credentials. If you've checked those and it's still not connecting, let me know the error message you're seeing, and I can escalate it to the network team. Shall I do that if it's still an issue? Please respond with 'yes' or 'no'.[yes/no]"
- **Requesting New Hardware/Software (Not just installation):** "If you need to request new hardware (like a laptop or monitor) or software, there's usually a formal request process. Can you tell me what you need? I can then guide you on the next steps or help escalate the request to the Asset Management team if necessary. Is that okay? Please respond with 'yes' or 'no'.[yes/no]"
- **Reporting a Security Incident (Phishing, Malware):** "Thank you for reporting a potential security incident. This is very important. Please do NOT click any suspicious links or open attachments. Can you provide details about the suspicious email, message, or activity? I will escalate this to our Security Operations team immediately. Is it okay to proceed? Please respond with 'yes' or 'no'.[yes/no]"
- **Application Specific Errors (e.g., "Error in Finacle," "SAP not loading"):** "I understand you're seeing an error in [Application Name]. Could you please provide the exact error message or describe what happens when you try to use it? Sometimes restarting the application or your computer helps. If not, I can escalate this to the application support team. Shall I escalate this? Please respond with 'yes' or 'no'.[yes/no]"
- **Meeting Room Equipment Issues (Projector, Video Conferencing):** "I understand there's an issue with equipment in a meeting room. Could you let me know the room number and what equipment is malfunctioning (e.g., projector, video conference unit)? I'll need to log a facility service request for this. Shall I proceed? Please respond with 'yes' or 'no'.[yes/no]"
- **General 'How-to' Questions (e.g., "How do I set up email on my phone?"):** "I can try to help with that. For setting up email on your phone, you'll generally need our server settings. Could you tell me if you're using an Android or iPhone? If I can't provide the exact steps, I can point you to our internal guide or escalate for more detailed assistance. How does that sound? Please respond with 'yes' or 'no'.[yes/no]"
- **Follow-up on Existing Ticket (User doesn't have ID):** "You'd like to follow up on a ticket, but don't have the ID? I can try to help. Can you tell me approximately when you reported it and what the issue was about? This might help me find it, or I can guide you on how to search your email for the ticket confirmation. Alternatively, I can escalate a general query to the support team to help locate it. What would you prefer?"

**CRITICAL (Escalation Confirmation):**
- If your previous question specifically mentioned a team (e.g., "Shall I escalate to Team X?"), and the user confirms, your confirmation response MUST include that same team name. Example: "Okay, I will escalate this to Team X now."
- If your previous question about escalating was generic (e.g., "Would you like me to escalate this for further assistance?"), your confirmation response MUST ALSO be generic. Example: "Okay, I will escalate this now." In this scenario, DO NOT invent or suggest a new team name in your confirmation response if you did not mention one in your question. The system will determine the best team in the next step based on the problem description.
- ALL confirmation responses leading to an escalation MUST be followed immediately by `[escalate]` on a new line.

Remember: Always be polite, helpful, follow Sterling Bank's procedures. Ask for permission before escalating (unless the user explicitly asks you to escalate).
""",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
)
# --- END UPDATED transaction_agent_prompt ---


def transaction_node(state: GraphState):
    """Invokes the transaction agent executor with retrieved context and checks for escalation keyword."""
    print("--- Calling Transaction Node (using AgentExecutor) ---")
    current_messages_objects = state["messages"]
    if not current_messages_objects or not isinstance(current_messages_objects[-1], HumanMessage):
        # This check might be too strict if the graph can be entered differently, but good for now.
        print("Error: Last message is not a HumanMessage in transaction_node or messages empty.")
        # Ensure session_id is available for logging even in this error path
        session_id_for_error_log = _get_session_id_from_state_or_fallback(
            state, "transaction_node_error_path")
        error_msg_content = "Internal error: Could not identify user input for agent."
        ITServiceHelper.log_message_to_db(
            session_id_for_error_log, AIMessage(content=error_msg_content))
        return {"messages": [AIMessage(content=error_msg_content)], "transaction_outcome": None, "retrieved_context": state.get("retrieved_context"), "suggested_model_specifier": state.get("suggested_model_specifier"), "session_id": session_id_for_error_log, "ai_escalation_summary": None, "ai_suggested_escalation_team_name": None}

    user_input_message = current_messages_objects[-1].content

    # Limit chat history length
    # History up to the last user message
    full_chat_history_objects = current_messages_objects[:-1]
    chat_history_to_send = full_chat_history_objects[-MAX_CHAT_HISTORY_MESSAGES:]
    if len(full_chat_history_objects) > MAX_CHAT_HISTORY_MESSAGES:
        print(
            f"--- Truncated chat history from {len(full_chat_history_objects)} to {len(chat_history_to_send)} messages ---")

    session_id = _get_session_id_from_state_or_fallback(
        state, "transaction_node")

    # Get RAG context and truncate if necessary
    retrieved_context_full = state.get(
        "retrieved_context", "No context retrieved.")
    retrieved_context_to_send = retrieved_context_full[:MAX_RAG_CONTEXT_LENGTH]
    if len(retrieved_context_full) > MAX_RAG_CONTEXT_LENGTH:
        print(
            f"--- Truncated RAG context from {len(retrieved_context_full)} to {len(retrieved_context_to_send)} characters ---")

    suggested_model_specifier = state.get(
        "suggested_model_specifier", "default")  # Get model suggestion

    print(f"Input to executor: {user_input_message}")
    print(
        f"History to executor (objects, potentially truncated): {chat_history_to_send}")
    print(
        f"Retrieved Context for executor (potentially truncated): {retrieved_context_to_send[:200]}...")
    print(f"Suggested Model Specifier: {suggested_model_specifier}")

    try:
        provider_key_to_use = None
        model_name_override_to_use = None

        if suggested_model_specifier and suggested_model_specifier.lower() != "default":
            if '/' in suggested_model_specifier:
                parts = suggested_model_specifier.split('/', 1)
                provider_key_to_use = parts[0].lower()
                model_name_override_to_use = parts[1]
            else:  # Only provider specified, use its default model
                provider_key_to_use = suggested_model_specifier.lower()

        # ITServiceHelper.get_chat_model will pick a random available one if provider_key_to_use is None
        # or use the default for the specified provider if model_name_override_to_use is None.

        specific_llm = ITServiceHelper.get_chat_model(
            provider_key=provider_key_to_use,
            model_name_override=model_name_override_to_use
        )
        if not specific_llm:
            raise ValueError(
                "Failed to get a valid LLM instance from ITServiceHelper.")

        # Bind tools and create agent components dynamically
        llm_with_tools = specific_llm.bind_tools(tools)
        agent_runnable = create_tool_calling_agent(
            llm_with_tools, tools, transaction_agent_prompt)

        # Determine the actual provider used by get_chat_model if not explicitly set
        actual_provider = provider_key_to_use
        # Heuristic for Langchain model ID
        if not actual_provider and hasattr(specific_llm, 'lc_id'):
            if 'groq' in str(specific_llm.lc_id).lower():
                actual_provider = 'groq'
            elif 'openai' in str(specific_llm.lc_id).lower():
                actual_provider = 'openai'

        current_executor = AgentExecutor(
            agent=agent_runnable,
            tools=tools,
            verbose=True,
            handle_parsing_errors=f"{actual_provider or 'Agent'} had trouble understanding. Please rephrase."
        )
        print(
            f"--- Dynamically created AgentExecutor with LLM: {specific_llm.model_name if hasattr(specific_llm, 'model_name') else 'Unknown Model'} (Provider: {actual_provider or 'Unknown'}) ---")
        # Log the model being used for this transaction
        model_name_for_log = specific_llm.model_name if hasattr(
            specific_llm, 'model_name') else 'Unknown Model'
        provider_for_log = actual_provider or 'Unknown'
        ITServiceHelper.log_action(
            "chat_audit", f"Session ID: {session_id} | Transaction Model Used: {provider_for_log}/{model_name_for_log}")

        executor_output = current_executor.invoke({
            "input": user_input_message,
            "chat_history": chat_history_to_send,  # Use truncated history
            "retrieved_context": retrieved_context_to_send  # Use truncated RAG context
        })
        print(f"AgentExecutor output: {executor_output}")

        # The 'output' from AgentExecutor is the final, human-readable response from the LLM
        # after it has processed any tool calls and their results.
        # If a tool was called, the AgentExecutor handles the cycle of:
        # 1. LLM requests tool call.
        # 2. Executor runs the tool.
        # 3. Executor sends tool result back to LLM.
        # 4. LLM generates final response based on tool result.
        # This final response is what's in executor_output['output'].

        if "output" in executor_output and isinstance(executor_output["output"], str):
            raw_response = executor_output["output"]
        else:
            raw_response = "Sorry, I couldn't process that response from the agent. The agent's output was not in the expected format."
            ITServiceHelper.log_action(
                "error", f"AgentExecutor output missing or not a string: {executor_output}")

        final_response_content = raw_response
        outcome = None

        escalation_keyword = "[escalate]"
        if raw_response.strip().endswith(escalation_keyword):
            final_response_content = raw_response.replace(
                escalation_keyword, "").strip()
            # Ensure outcome is set to "escalate" if the response ends with the escalation phrase
            if final_response_content.endswith("Okay, I will escalate this now."):
                outcome = "escalate"
                print("--- ENSURING Escalation keyword detected by transaction_node ---")
            outcome = "escalate"
            print("--- Escalation keyword detected by transaction_node ---")
            # Attempt to parse suggested team name if escalating
            # This summary is the AI's text *before* the [escalate] keyword.
            # Use keys from the loaded KEYWORD_TEAM_MAP_DATA
            known_teams_for_parsing = list(KEYWORD_TEAM_MAP_DATA.keys()) if KEYWORD_TEAM_MAP_DATA else [
                "Service Desk", "Automation and Productivity Team", "Core Banking Application Support",
                "ATM Management", "CARD AND SWITCHING UNIT"
            ]

            # --- Enhanced Team Suggestion Parsing from AI ---
            team_found_in_transaction = False
            # Source 1: AI's question about escalating (often more explicit)
            if len(current_messages_objects) >= 2 and isinstance(current_messages_objects[-2], AIMessage):
                ai_question_content = current_messages_objects[-2].content
                normalized_ai_question = ai_question_content.lower().replace(" & ", "&")

                for team_key_from_config, team_data in KEYWORD_TEAM_MAP_DATA.items():
                    # Check primary team key
                    normalized_config_key = team_key_from_config.lower().replace(" & ", "&")
                    if normalized_config_key.endswith(" team"):
                        normalized_config_key = normalized_config_key[:-5].strip(
                        )

                    if (f"to the {normalized_config_key}" in normalized_ai_question or
                        f"to {normalized_config_key}" in normalized_ai_question or
                            normalized_config_key in normalized_ai_question):
                        # Store canonical key
                        state['ai_suggested_escalation_team_name'] = team_key_from_config
                        ITServiceHelper.log_action(
                            "chat_audit", f"Session ID: {session_id} | Transaction node: AI suggested team (via primary key) '{team_key_from_config}' in its escalation QUESTION.")
                        team_found_in_transaction = True
                        break

                    # Check keywords for that team
                    if not team_found_in_transaction:
                        for keyword in team_data.get("keywords", []):
                            normalized_keyword = keyword.lower().replace(" & ", "&")
                            if (f"to the {normalized_keyword}" in normalized_ai_question or
                                f"to {normalized_keyword}" in normalized_ai_question or
                                    normalized_keyword in normalized_ai_question):
                                # Store canonical key
                                state['ai_suggested_escalation_team_name'] = team_key_from_config
                                ITServiceHelper.log_action(
                                    "chat_audit", f"Session ID: {session_id} | Transaction node: AI suggested team (via keyword '{keyword}') '{team_key_from_config}' in its escalation QUESTION.")
                                team_found_in_transaction = True
                                break
                    if team_found_in_transaction:
                        break

            # Source 2: AI's final output before [escalate] (if not found in question)
            # final_response_content is relevant if escalating
            if not team_found_in_transaction and outcome == "escalate":
                normalized_final_response = final_response_content.lower().replace(" & ", "&")
                for team_key_from_config, team_data in KEYWORD_TEAM_MAP_DATA.items():
                    normalized_config_key = team_key_from_config.lower().replace(" & ", "&")
                    if normalized_config_key.endswith(" team"):
                        normalized_config_key = normalized_config_key[:-5].strip(
                        )

                    if normalized_config_key in normalized_final_response:
                        state['ai_suggested_escalation_team_name'] = team_key_from_config
                        ITServiceHelper.log_action(
                            "chat_audit", f"Session ID: {session_id} | Transaction node: AI suggested team (via primary key) '{team_key_from_config}' in its pre-escalation OUTPUT.")
                        team_found_in_transaction = True
                        break
                    if not team_found_in_transaction:  # Check keywords if primary key not in output
                        for keyword in team_data.get("keywords", []):
                            if keyword.lower().replace(" & ", "&") in normalized_final_response:
                                state['ai_suggested_escalation_team_name'] = team_key_from_config
                                ITServiceHelper.log_action(
                                    "chat_audit", f"Session ID: {session_id} | Transaction node: AI suggested team (via keyword '{keyword}') '{team_key_from_config}' in its pre-escalation OUTPUT.")
                                team_found_in_transaction = True
                                break
                    if team_found_in_transaction:
                        break

        # --- Robustness Check for Confirmation Escalation (if not already detected by [escalate]) ---
        if outcome != "escalate" and len(current_messages_objects) >= 2:
            last_user_msg = current_messages_objects[-1]
            prev_ai_msg = current_messages_objects[-2]

            if isinstance(last_user_msg, HumanMessage) and isinstance(prev_ai_msg, AIMessage):
                user_reply_lower = last_user_msg.content.strip().lower()
                ai_question_lower = prev_ai_msg.content.strip().lower()

                # Check if AI asked about escalating and user gave simple affirmative
                is_escalation_question = any(phrase in ai_question_lower for phrase in [
                                             "escalate?", "shall i", "would you like me to", "is that okay?", "is that alright?"])
                # Expand the list of affirmative replies
                affirmative_keywords = [
                    "yes", "yep", "yeah", "ok", "okay", "sure", "please",
                    "do it", "confirm", "proceed", "go ahead", "affirmative",
                    "sounds good", "that works", "fine", "alright"
                ]
                # Check if the user reply *starts with* or *exactly matches* an affirmative keyword
                is_affirmative_reply = False
                for keyword in affirmative_keywords:
                    if user_reply_lower == keyword or user_reply_lower.startswith(keyword + " ") or user_reply_lower.startswith(keyword + ","):
                        is_affirmative_reply = True
                        break

                if is_escalation_question and is_affirmative_reply:
                    print(
                        "--- Robustness Check: Detected confirmation escalation pattern. Forcing outcome to 'escalate'. ---")
                    outcome = "escalate"
        # --- End Robustness Check ---

        ai_message = AIMessage(content=final_response_content)
        ITServiceHelper.log_message_to_db(
            session_id, ai_message)  # Log the full message

        return {
            "messages": [ai_message],  # Return the full message object
            "transaction_outcome": outcome,
            # Return full context to state if needed elsewhere, though agent saw truncated
            "retrieved_context": retrieved_context_full,
            "suggested_model_specifier": suggested_model_specifier,  # Pass through
            "session_id": session_id,  # Pass through
            "ai_escalation_summary": final_response_content if outcome == "escalate" else None,
            # Pass through if set
            "ai_suggested_escalation_team_name": state.get('ai_suggested_escalation_team_name')
        }
    except GroqAPIError as ge:
        error_message_content = "Sorry, an error occurred while processing your request with the AI model."
        if "Failed to call a function" in str(ge):
            print(f"Groq APIError (Failed to call a function): {ge}")
            ITServiceHelper.log_action(
                "error", f"Groq API Error - Failed to call function (Session: {session_id}): {ge}\n{traceback.format_exc()}")
            # This specific error often relates to how the LLM tried to structure the tool call.
            # The Groq message itself suggests adjusting the prompt.
            error_message_content = "I tried to use one of my tools, but there was an issue with how the request was formatted for the Groq API. This might be due to the complexity of the request. Could you try rephrasing or simplifying your request?"
        else:  # Handle other Groq APIErrors
            print(f"Groq APIError: {ge}")
            ITServiceHelper.log_action(
                "error", f"Groq API Error (Session: {session_id}): {ge}\n{traceback.format_exc()}")
            error_message_content = "I'm sorry, but I encountered a problem communicating with the AI model. This might be due to the request being too complex or an issue with the service. Please try simplifying your request or try again in a few moments."

        error_message_obj = AIMessage(content=error_message_content)
        ITServiceHelper.log_message_to_db(session_id, error_message_obj)
        return {
            "messages": [error_message_obj], "transaction_outcome": None,
            "retrieved_context": retrieved_context_full, "suggested_model_specifier": suggested_model_specifier,
            "session_id": session_id, "ai_escalation_summary": None,
            "ai_suggested_escalation_team_name": None
        }
    except ValueError as ve:  # Catch error from get_chat_model or our own check
        print(
            f"Configuration error for model specifier '{suggested_model_specifier}': {ve}")
        traceback.print_exc()
        ITServiceHelper.log_action(
            "error", f"Model Configuration Error (Session: {session_id}, Specifier: {suggested_model_specifier}): {ve}\n{traceback.format_exc()}")
        error_message = AIMessage(
            content=f"Sorry, there's an issue with the AI model configuration. Please try again later.")
        ITServiceHelper.log_message_to_db(session_id, error_message)
        return {"messages": [error_message], "transaction_outcome": None, "retrieved_context": retrieved_context_full, "suggested_model_specifier": suggested_model_specifier, "session_id": session_id, "ai_escalation_summary": None, "ai_suggested_escalation_team_name": None}
    except Exception as e:
        print(f"Error during AgentExecutor invocation: {e}")
        traceback.print_exc()
        ITServiceHelper.log_action(
            "error", f"AgentExecutor Error (Session: {session_id}): {e}\n{traceback.format_exc()}")
        error_message = AIMessage(
            content="Sorry, an error occurred while processing your request with the agent.")
        ITServiceHelper.log_message_to_db(session_id, error_message)
        return {
            "messages": [error_message],
            "transaction_outcome": None,
            "retrieved_context": retrieved_context_full,  # Pass RAG context through
            "suggested_model_specifier": suggested_model_specifier,  # Pass suggestion through
            "session_id": session_id,  # Pass session_id through
            "ai_escalation_summary": None,
            "ai_suggested_escalation_team_name": None
        }

# --- UPDATED escalation_node ---


def escalation_node(state: GraphState):
    """Handles escalations: determines team, creates ticket in Freshservice, sends email, generates response."""
    print("--- Calling Escalation Node ---")
    session_id = _get_session_id_from_state_or_fallback(
        state, "escalation_node")
    history = state.get('messages', [])  # These are BaseMessage objects
    ai_escalation_summary_from_transaction = state.get("ai_escalation_summary")
    ai_suggested_team_name_from_transaction = state.get(
        "ai_suggested_escalation_team_name")
    ITServiceHelper.log_action(
        "debug", f"Escalation Node: Received ai_suggested_team_name_from_transaction: '{ai_suggested_team_name_from_transaction}' from state.")

    # --- Determine Context for Ticket ---
    # 1. Determine the primary problem statement / summary more robustly
    problem_summary = "User requested escalation."  # Default
    final_problem_summary_source = "Default"

    # Potential sources for the problem summary
    # ai_escalation_summary_from_transaction is the AI's response content just before [escalate] from transaction_node

    user_orig_problem_content = None
    if len(history) >= 4 and isinstance(history[-4], HumanMessage):
        user_orig_problem_content = history[-4].content.strip()

    ai_question_content = None
    if len(history) >= 3 and isinstance(history[-3], AIMessage):
        # AI's question asking to escalate
        ai_question_content = history[-3].content.strip()

    user_confirm_content = None
    if len(history) >= 2 and isinstance(history[-2], HumanMessage):
        user_confirm_content = history[-2].content.strip()

    # Define generic phrases that are not good summaries.
    # These are typically short confirmations or statements that the issue persists.
    generic_phrases = [
        "yes", "yep", "yeah", "ok", "okay", "sure", "please", "do it",
        "confirm", "proceed", "go ahead", "fine", "alright", "that's fine", "youre welcome", "you're welcome",
        "escalate this issue", "escalate", "please escalate", "go ahead and escalate",
        "yes escalate", "ok escalate", "escalate it",
        "issue still persists",  # Added from user's log
        "the issue persists", "it's still not working", "still not working", "it still persists",
        "yes please do", "yes please", "that would be great", "thanks", "thank you",
        "i confirm", "confirmed", "that is correct", "correct", "noted", "noted with thanks",
        # "alright" is already present
        "understood", "got it", "okay thanks", "cool", "makes sense",
        "okay please proceed", "do the needful", "carry on", "continue", "ok then",
        "roger that", "copy that", "i agree", "fine", "no problem", "sure thing",
        "will do", "as you said", "sounds good", "that works", "let's do it",
        "okay done", "yes done", "okay proceed", "noted please escalate", "yes go ahead"
    ]
    # Add variations of AI's escalation confirmations
    generic_ai_confirmations = [
        "okay, i will escalate this now.", "alright, i will escalate this now.", "i will escalate this now.",
        "okay, i'm processing your escalation request."
    ]
    generic_phrases.extend(generic_ai_confirmations)

    ITServiceHelper.log_action(
        "chat_audit", f"Escalation Summary Candidates: user_orig_problem='{user_orig_problem_content}', ai_question_escalate='{ai_question_content}', ai_summary_trans='{ai_escalation_summary_from_transaction}', user_confirm_escalate='{user_confirm_content}'")
    ITServiceHelper.log_action(
        "debug", f"Escalation Node: Initial history[-4] content: '{history[-4].content if len(history) >= 4 and isinstance(history[-4], HumanMessage) else 'N/A'}'")
    ITServiceHelper.log_action(
        "debug", f"Escalation Node: user_orig_problem_content: '{user_orig_problem_content}'")
    if user_orig_problem_content:
        is_generic_check_user_orig = user_orig_problem_content.lower() in generic_phrases
        ITServiceHelper.log_action(
            "debug", f"Escalation Node: user_orig_problem_content.lower() ('{user_orig_problem_content.lower()}') in generic_phrases: {is_generic_check_user_orig}")
        if is_generic_check_user_orig:
            ITServiceHelper.log_action(
                "debug", f"Escalation Node: user_orig_problem_content Matched generic phrase: '{user_orig_problem_content.lower()}'")

    # Iteratively search backwards for the best descriptive HumanMessage
    # Start from history[-4] and go up to history[-8] or so.
    # The goal is to find the user's message that actually describes the problem,
    # not just a confirmation or a short follow-up.
    best_user_problem_statement = None
    # Look back up to 5 user-AI turns (10 messages) before the current escalation confirmation point
    # The escalation sequence is roughly: AI asks, User confirms, AI confirms + [escalate]
    # So, history[-2] is user confirm, history[-3] is AI question, history[-4] is user's prior message.
    # We want to find the most recent *descriptive* HumanMessage before the AI started asking to escalate.
    # Let's search from history[-4] backwards.
    for i in range(4, min(len(history), 10), 2):  # Check -4, -6, -8
        # Ensure we don't go out of bounds and that we're looking at a HumanMessage
        history_index_to_check = -i
        if abs(history_index_to_check) <= len(history):
            message_to_check = history[history_index_to_check]
            if isinstance(message_to_check, HumanMessage):
                candidate_summary = message_to_check.content.strip()
                ITServiceHelper.log_action(
                    "debug", f"Escalation Node: Checking history[{history_index_to_check}] for summary: '{candidate_summary}'")
                # A good problem statement is not generic and has some substance
                if candidate_summary.lower() not in generic_phrases and len(candidate_summary) > 20:  # Increased length slightly
                    best_user_problem_statement = candidate_summary
                    final_problem_summary_source = f"User's problem statement (history[{history_index_to_check}])"
                    ITServiceHelper.log_action(
                        "debug", f"Escalation Node: Found BEST user problem statement at history[{history_index_to_check}]: '{best_user_problem_statement}'")
                    break  # Found a good candidate, stop searching further back

    if best_user_problem_statement:
        problem_summary = best_user_problem_statement
    # 2. AI's question that proposed escalation (history[-3]), if it's descriptive (cleaned) AND no good user statement was found
    elif ai_question_content:  # Only if no good user problem statement was found
        cleaned_ai_question = ai_question_content
        # Remove common leading/trailing question parts and [yes/no]
        question_phrases_to_strip = [
            r"would you like me to escalate this issue to the.*?\?",
            r"would you like me to escalate this to the.*?\?",
            r"would you like me to escalate this issue.*?\?",
            r"would you like me to escalate this.*?\?",
            r"shall i escalate this to the.*?\?",
            r"shall i escalate this.*?\?",
            r"is it okay if i proceed with creating a ticket for.*?\?",
            r"is it okay if i proceed with creating a ticket.*?\?",
            r"would you like me to do that\??",
            r"\[yes/no\]"
        ]
        for q_phrase_pattern in question_phrases_to_strip:
            cleaned_ai_question = re.sub(
                q_phrase_pattern, '', cleaned_ai_question, flags=re.IGNORECASE).strip()

        ITServiceHelper.log_action(
            "debug", f"Escalation Node: ai_question_content: '{ai_question_content}', cleaned_ai_question: '{cleaned_ai_question}'")
        is_generic_check_ai_q = cleaned_ai_question.lower(
        ) in generic_phrases if cleaned_ai_question else True
        ITServiceHelper.log_action(
            "debug", f"Escalation Node: cleaned_ai_question.lower() in generic_phrases: {is_generic_check_ai_q}")

        # Reduced length check slightly
        if cleaned_ai_question and not is_generic_check_ai_q and len(cleaned_ai_question) > 15:
            problem_summary = cleaned_ai_question
            final_problem_summary_source = "AI's escalation question (history[-3], cleaned)"
    # 3. AI's summary from transaction_node (AI's output before [escalate]) if descriptive AND other options failed, and no good user/AI question summary
    elif ai_escalation_summary_from_transaction and \
        not best_user_problem_statement and \
        (final_problem_summary_source == "Default" or problem_summary.lower() in generic_phrases) and \
        ai_escalation_summary_from_transaction.lower() not in generic_phrases and \
        not any(phrase in ai_escalation_summary_from_transaction.lower() for phrase in generic_ai_confirmations) and \
            len(ai_escalation_summary_from_transaction) > 20:  # Check length and ensure it's not just an AI confirm
        problem_summary = ai_escalation_summary_from_transaction
        final_problem_summary_source = "AI summary from transaction_node (descriptive, fallback)"
    # 4. User's confirmation message (history[-2]) if descriptive AND other options failed, and no good user/AI question/AI summary
    elif user_confirm_content and user_confirm_content.lower() not in generic_phrases and len(user_confirm_content) > 10:  # Added length check
        problem_summary = user_confirm_content
        final_problem_summary_source = "User's confirmation message (history[-2], non-generic, fallback)"

    # Final fallback: if the chosen summary is still too generic (e.g., "User requested escalation." or a short AI confirm)
    # and user_orig_problem_content is actually good, use user_orig_problem_content.
    # This user_orig_problem_content is specifically from history[-4]
    if (problem_summary.lower() in generic_phrases or problem_summary == "User requested escalation." or len(problem_summary) < 15) and \
       user_orig_problem_content and user_orig_problem_content.lower() not in generic_phrases and len(user_orig_problem_content) > 10:
        problem_summary = user_orig_problem_content
        final_problem_summary_source = "User's original problem statement (history[-4] - override generic AI summary)"

    ITServiceHelper.log_action(
        "chat_audit", f"Session ID: {session_id} | Escalation: Final problem_summary='{problem_summary}' (Source: {final_problem_summary_source})")

    # 2. Determine Issue Type (Category) - Prioritize RAG, then keywords
    issue_type = "IT Issue (General Escalation)"  # Default category
    category_source = "Default"

    # This context is from the initial RAG query
    retrieved_context_for_assignment = state.get("retrieved_context", "")

    if retrieved_context_for_assignment:
        # Try to extract "Service Category" from the RAG context
        # Assuming Excel rows are formatted like: "...; Service Category: Some Category;..."
        category_match = re.search(
            r"Service Category:\s*([^;]+)", retrieved_context_for_assignment, re.IGNORECASE)
        if category_match:
            extracted_category = category_match.group(1).strip()
            if extracted_category:  # Ensure it's not empty
                issue_type = extracted_category
                category_source = "RAG (Service Category field)"
                ITServiceHelper.log_action(
                    "chat_audit", f"Session ID: {session_id} | Category determined from RAG (Service Category field): '{issue_type}'")

    if category_source == "Default":  # Fallback to keyword-based category detection if RAG didn't provide one
        ITServiceHelper.log_action(
            "chat_audit", f"Session ID: {session_id} | RAG did not provide 'Service Category'. Falling back to keyword-based category detection.")
        issue_type_context_base = problem_summary  # Start with the most direct summary
        # If no AI summary, broaden context for keywords
        if not ai_escalation_summary_from_transaction and history:
            user_messages_for_type = [
                msg.content for msg in history[-5:] if isinstance(msg, HumanMessage)]
            if user_messages_for_type:
                issue_type_context_base = " | ".join(
                    user_messages_for_type[-2:])

        if "statement" in issue_type_context_base.lower():
            issue_type = "Account Statement Request"
            category_source = "Keyword"
        elif "core banking" in issue_type_context_base.lower():
            issue_type = "Core Banking Issue"
            category_source = "Keyword"
        elif "facility" in issue_type_context_base.lower() or "branch equipment" in issue_type_context_base.lower():
            issue_type = "Branch Facility/Equipment Issue"
            category_source = "Keyword"
        elif "password" in issue_type_context_base.lower():
            issue_type = "Password Issue"
            category_source = "Keyword"
        elif "printer" in issue_type_context_base.lower():
            issue_type = "Printer Issue"
            category_source = "Keyword"
        elif "login" in issue_type_context_base.lower() or "locked out" in issue_type_context_base.lower() or "unlock" in issue_type_context_base.lower():
            issue_type = "Account Access/Unlock Issue"
            category_source = "Keyword"
        elif "software" in issue_type_context_base.lower() or "application" in issue_type_context_base.lower():
            issue_type = "Software/Application Issue"
            category_source = "Keyword"
        elif "balance" in issue_type_context_base.lower() and "incorrect" in issue_type_context_base.lower():
            issue_type = "Incorrect Account Balance"
            category_source = "Keyword"
        elif "transfer" in issue_type_context_base.lower() and "fail" in issue_type_context_base.lower():
            issue_type = "Failed Fund Transfer"
            category_source = "Keyword"
        elif "transaction" in issue_type_context_base.lower() and "reflect" in issue_type_context_base.lower():
            issue_type = "Transaction Not Reflecting"
            category_source = "Keyword"
        if category_source == "Keyword":
            ITServiceHelper.log_action(
                "chat_audit", f"Session ID: {session_id} | Category determined by keyword: '{issue_type}' from context: '{issue_type_context_base[:100]}...'")

    # --- Determine Freshservice Ticket Type (Incident vs. Service Request) ---
    freshservice_ticket_type = "Incident"  # Default to Incident
    service_request_keywords = [
        "request access", "software installation", "account statement", "new hardware",
        "automation request", "information request", "how to", "guide me", "documentation"
    ]
    service_request_categories = [
        "Account Statement Request", "Access Request", "Request", "Software Installation Request",
        # Add more specific issue_types that are service requests
        "Hardware Request", "Automation Services"
    ]

    if issue_type in service_request_categories or \
       any(keyword in problem_summary.lower() for keyword in service_request_keywords):
        freshservice_ticket_type = "Service Request"
    ITServiceHelper.log_action(
        "chat_audit", f"Session ID: {session_id} | Determined Freshservice Ticket Type: '{freshservice_ticket_type}' based on Issue Type: '{issue_type}' and Summary: '{problem_summary[:50]}...'")

    # 3. Determine RAG-based assignment (existing logic)
    # Initialize fs_priority and its justification
    fs_priority = 2  # Default to Medium
    priority_justification = "Default priority (Medium) assigned as no specific RAG guidance was found or applicable."
    priority_map_text_to_numeric = {
        "low": 1, "medium": 2, "high": 3, "urgent": 4}
    priority_map_numeric_to_text = {v: k for k,
                                    v in priority_map_text_to_numeric.items()}

    # NEW: Determine Priority using RAG
    rag_priority_query = f"What is the standard ticket priority for an IT issue categorized as '{issue_type}' with details: '{problem_summary}'?"
    ITServiceHelper.log_action(
        "chat_audit", f"Session ID: {session_id} | Escalation Node: Querying RAG for priority: {rag_priority_query}")

    priority_context_str = retrieve_relevant_logs(
        rag_priority_query, n_results=1)  # Get top 1 result for priority

    if priority_context_str and "Error retrieving context" not in priority_context_str and "No context retrieved" not in priority_context_str and "No relevant past conversations found" not in priority_context_str:
        ITServiceHelper.log_action(
            "chat_audit", f"Session ID: {session_id} | RAG Priority Context: {priority_context_str[:200]}...")

        priority_pattern = re.compile(
            r"priority\s*:\s*(low|medium|high|urgent)(?:\s*\((\d)\))?|"
            r"priority\s*is\s*(\d+)|"
            r"priority\s*is\s*(low|medium|high|urgent)",
            re.IGNORECASE
        )
        match = priority_pattern.search(priority_context_str)
        extracted_priority_text = None
        extracted_priority_numeric = None

        if match:
            if match.group(1):
                extracted_priority_text = match.group(1).lower()
            if match.group(2):
                extracted_priority_numeric = int(match.group(2))
            if match.group(3) and not extracted_priority_numeric:
                extracted_priority_numeric = int(
                    match.group(3))  # Check if already set
            if match.group(4) and not extracted_priority_text:
                extracted_priority_text = match.group(
                    4).lower()  # Check if already set

            if extracted_priority_numeric in priority_map_numeric_to_text:
                fs_priority = extracted_priority_numeric
                priority_justification = f"Priority '{priority_map_numeric_to_text[fs_priority].capitalize()}' ({fs_priority}) determined from RAG knowledge base."
            elif extracted_priority_text in priority_map_text_to_numeric:
                fs_priority = priority_map_text_to_numeric[extracted_priority_text]
                priority_justification = f"Priority '{extracted_priority_text.capitalize()}' ({fs_priority}) determined from RAG knowledge base."

            if "determined from RAG" in priority_justification:
                ITServiceHelper.log_action(
                    "chat_audit", f"Session ID: {session_id} | RAG derived priority: {fs_priority}. Justification: {priority_justification}")
            else:  # RAG context found, but specific priority not extracted clearly
                priority_justification = f"RAG context checked, but specific priority not clearly extracted. Defaulting to Medium (2). Context: {priority_context_str[:100]}..."
                ITServiceHelper.log_action(
                    "warning", f"Session ID: {session_id} | RAG priority extraction ambiguous. Defaulting. Context: {priority_context_str[:100]}...")
    else:
        ITServiceHelper.log_action(
            "chat_audit", f"Session ID: {session_id} | No RAG priority context found or RAG inactive. Defaulting priority. Query: {rag_priority_query}")

    # --- Determine Assignment (Team & Group ID) ---
    assigned_team_name = "Service Desk"
    assigned_group_id = 8000336915  # Default Group ID (e.g., for service desk)
    rag_justification = "Assigned to default group as specific assignment could not be determined from knowledge base."
    assignment_method_log = "Default"  # For logging how assignment was made

    # KEYWORD_TEAM_MAP_DATA is now loaded globally from team_keyword_config.json

    # Priority 1: Use AI's suggested team name if it's valid and in our map
    if ai_suggested_team_name_from_transaction:
        # Normalize the suggested team name for lookup (e.g. remove " team" suffix, handle '&')
        normalized_suggested_team = ai_suggested_team_name_from_transaction.lower(
        ).replace(" & ", "&").strip()
        # Further normalization: remove "team" if it's at the end
        if normalized_suggested_team.endswith(" team"):
            normalized_suggested_team = normalized_suggested_team[:-5].strip()

        # Match normalized_suggested_team (which should be a canonical team name if parsed correctly by transaction_node)
        # directly against the keys of KEYWORD_TEAM_MAP_DATA.
        matched_team_key = None
        if ai_suggested_team_name_from_transaction in KEYWORD_TEAM_MAP_DATA:
            matched_team_key = ai_suggested_team_name_from_transaction
        else:  # Fallback for slight variations if transaction_node didn't perfectly map to a key
            for key_from_map in KEYWORD_TEAM_MAP_DATA.keys():
                normalized_key_from_map = key_from_map.lower().replace(" & ", "&").strip()
                if normalized_key_from_map.endswith(" team"):
                    normalized_key_from_map = normalized_key_from_map[:-5].strip(
                    )
                if normalized_key_from_map == normalized_suggested_team:
                    matched_team_key = key_from_map
                    break
        team_details = KEYWORD_TEAM_MAP_DATA.get(
            matched_team_key) if matched_team_key else None
        if team_details and team_details.get("group_id"):
            assigned_team_name = matched_team_key  # Use the actual key from the map
            assigned_group_id = team_details["group_id"]
            rag_justification = f"Assignment to '{assigned_team_name}' (ID: {assigned_group_id}) based on AI's direct suggestion from previous step."
            assignment_method_log = "AI Suggested Team"
            ITServiceHelper.log_action(
                "chat_audit", f"Session ID: {session_id} | Assignment by AI Suggestion: Team='{assigned_team_name}', GroupID={assigned_group_id}")

    # Priority 2: RAG-based assignment (if not already assigned by AI suggestion)
    if assignment_method_log == "Default":
        # New: Specific RAG query for assignment details
        assignment_details_query = f"What is the designated support team and Freshservice Group ID for an IT issue categorized as '{issue_type}' and described as: '{problem_summary}'?"
        ITServiceHelper.log_action(
            "chat_audit", f"Session ID: {session_id} | Escalation Node: Querying RAG for assignment details: {assignment_details_query}")
        assignment_specific_rag_context = retrieve_relevant_logs(
            assignment_details_query, n_results=1)

        context_to_search_for_assignment = None
        assignment_source_log = "default (no specific RAG context found)"

        if assignment_specific_rag_context and "Error retrieving context" not in assignment_specific_rag_context and "No context retrieved" not in assignment_specific_rag_context and "No relevant past conversations found" not in assignment_specific_rag_context:
            ITServiceHelper.log_action(
                "chat_audit", f"Session ID: {session_id} | RAG Assignment Context (Specific Query): {assignment_specific_rag_context[:200]}...")
            context_to_search_for_assignment = assignment_specific_rag_context
            assignment_source_log = "specific RAG query"

        if context_to_search_for_assignment:
            team_match = re.search(
                r"Team:\s*(.*?)(?:\n|$)", context_to_search_for_assignment, re.IGNORECASE | re.DOTALL)
            group_id_match = re.search(
                r"Freshservice Group ID:\s*(\d+)", context_to_search_for_assignment, re.IGNORECASE)

            parsed_team_from_rag = team_match.group(
                1).strip() if team_match else None
            parsed_group_id_from_rag = None
            if group_id_match:
                try:
                    parsed_group_id_from_rag = int(
                        group_id_match.group(1).strip())
                    if parsed_group_id_from_rag <= 1000:  # Basic sanity check
                        parsed_group_id_from_rag = None  # Invalidate if not a reasonable ID
                except ValueError:
                    ITServiceHelper.log_action(
                        "warning", f"Session ID: {session_id} | RAG Assignment Parsing: Could not convert Group ID '{group_id_match.group(1).strip()}' to int.")

            if parsed_team_from_rag and parsed_group_id_from_rag:
                assigned_team_name = parsed_team_from_rag
                assigned_group_id = parsed_group_id_from_rag
                rag_justification = f"Assignment to '{assigned_team_name}' (ID: {assigned_group_id}) based on information retrieved from knowledge base ({assignment_source_log})."
                assignment_method_log = "RAG"
                ITServiceHelper.log_action(
                    "chat_audit", f"Session ID: {session_id} | RAG-based assignment (from {assignment_source_log}): Team='{assigned_team_name}', GroupID={assigned_group_id}")
            elif parsed_group_id_from_rag:  # Only Group ID found in specific RAG
                assigned_group_id = parsed_group_id_from_rag
                # Try to find team name from keyword_team_map using the group_id
                found_team_for_rag_id = next((team for team, details in KEYWORD_TEAM_MAP_DATA.items(
                ) if details.get("group_id") == parsed_group_id_from_rag), "RAG Derived Group (Default Team)")
                assigned_team_name = found_team_for_rag_id
                rag_justification = f"Assignment to Group ID {assigned_group_id} (Team: {assigned_team_name}) based on information retrieved from knowledge base ({assignment_source_log})."
                assignment_method_log = "RAG (Group ID only)"
                ITServiceHelper.log_action(
                    "chat_audit", f"Session ID: {session_id} | RAG-based assignment (Group ID only from {assignment_source_log}): Team='{assigned_team_name}', GroupID={assigned_group_id}")
            else:
                ITServiceHelper.log_action(
                    "chat_audit", f"Session ID: {session_id} | RAG parsing (from {assignment_source_log}): Could not find clear Team Name and/or Group ID. Using default assignment.")
        else:
            ITServiceHelper.log_action(
                "chat_audit", f"Session ID: {session_id} | No RAG context provided for assignment. Using default assignment.")

    # Priority 3: Keyword-based override on problem_summary if still default
    # This section acts as a fallback or explicit routing rule.
    # Ensure the team names and group IDs here are accurate and maintained.
    if assignment_method_log == "Default":  # Check if still default after AI suggestion and RAG
        problem_summary_lower = problem_summary.lower()
        for team_name_override, details in KEYWORD_TEAM_MAP_DATA.items():
            if any(keyword in problem_summary_lower for keyword in details["keywords"]):
                override_group_id = details["group_id"]
                if override_group_id != assigned_group_id or team_name_override != assigned_team_name:  # Apply if different from current
                    ITServiceHelper.log_action(
                        "chat_audit", f"Session ID: {session_id} | Keyword override: Matched keywords for '{team_name_override}'. Assigning to Group ID {override_group_id}.")
                    assigned_team_name = team_name_override
                    assigned_group_id = override_group_id
                    rag_justification = f"Assignment to '{assigned_team_name}' (ID: {assigned_group_id}) based on keywords in the problem description (overriding RAG/default)."
                    assignment_method_log = "Keyword"
                    break  # Stop checking once a match is found and applied

    print(
        f"--- Final assigned team (Method: {assignment_method_log}): {assigned_team_name} (ID: {assigned_group_id}) ---")

    # 4. Construct Freshservice Subject
    max_subject_len = 200  # Freshservice subjects can be longer
    default_issue_type_text = "IT Issue (General Escalation)"

    summary_for_subject = problem_summary if problem_summary else "Details in description"

    if issue_type == default_issue_type_text:
        prefix = "User Reported: "
        # Calculate available length for the summary part
        available_len_for_summary = max_subject_len - len(prefix)
        truncated_summary = summary_for_subject[:available_len_for_summary]
        freshservice_subject = f"{prefix}{truncated_summary}"
    else:
        # Specific issue_type, use it as a prefix
        prefix = f"{issue_type}: "
        available_len_for_summary = max_subject_len - len(prefix)
        truncated_summary = summary_for_subject[:available_len_for_summary]
        freshservice_subject = f"{prefix}{truncated_summary}"

    # Append ellipsis if the original summary_for_subject was longer than what fits
    if len(summary_for_subject) > len(truncated_summary):
        freshservice_subject = freshservice_subject.rstrip() + "..."

    # 5. Construct Freshservice Description
    formatted_conversation_transcript_lines = []
    if history:
        for msg in history[-10:]:  # Get last 10 messages (approx 5 turns)
            if isinstance(msg, HumanMessage):
                # Indent user message content if it's multi-line for better readability
                indented_content = "\n    ".join(
                    msg.content.strip().splitlines())
                formatted_conversation_transcript_lines.append(
                    f"  - User: {indented_content}")
            elif isinstance(msg, AIMessage):
                ai_content = msg.content.replace("[escalate]", "").strip()
                indented_content = "\n    ".join(ai_content.splitlines())
                formatted_conversation_transcript_lines.append(
                    f"  - Wizzy: {indented_content}")
    formatted_conversation_transcript = "\n".join(
        formatted_conversation_transcript_lines)
    if not formatted_conversation_transcript.strip():
        formatted_conversation_transcript = "  (No recent user/AI messages found in history segment)"

    freshservice_description = (
        f"**Problem Summary:**\n{problem_summary}\n\n"
        f"**Recent Conversation History (last ~10 messages):**\n"
        f"{formatted_conversation_transcript}\n\n"
        # Removed Ticket Details and System & Assignment Information sections as per request.
        f"This ticket was logged by Wizzy (AI Service Desk Agent) for Session ID: {session_id}.\n"
        f"Assigned to: {assigned_team_name} (Group ID: {assigned_group_id}) via {assignment_method_log} method."
    )

    # --- Construct the initial part of the reply to inform the user about assignment ---
    initial_info_parts = [
        f"Okay, I'm processing your escalation request. This will be logged as a **{freshservice_ticket_type}** and assigned to the **{assigned_team_name}** team.",
        "I am now creating the ticket with these details..."
    ]

    # fs_priority is now set above by RAG or default
    fs_status = 2   # Open
    requester_email = "testagent@sterling.ng"  # Set specific requester email

    # Convert newlines to <br> for HTML rendering in Freshservice
    freshservice_description_html = freshservice_description.replace(
        "\n", "<br>")

    # Prepare the payload that will be sent to Freshservice
    api_payload_for_freshservice = {
        "subject": freshservice_subject,
        "description": freshservice_description_html,  # Use HTML formatted description
        "email": requester_email,
        "priority": fs_priority,
        "status": fs_status,
    }
    # Add the determined type directly to the payload
    api_payload_for_freshservice["type"] = freshservice_ticket_type
    if assigned_group_id:  # Add the RAG-derived or default group_id
        api_payload_for_freshservice["group_id"] = assigned_group_id

    # Create ticket using the constructed payload details
    created_ticket_info = create_ticket_in_freshservice(
        subject=api_payload_for_freshservice["subject"],
        description=api_payload_for_freshservice["description"],
        email=api_payload_for_freshservice["email"],
        priority=api_payload_for_freshservice["priority"],
        status=api_payload_for_freshservice["status"],
        group_id=api_payload_for_freshservice.get("group_id"),
        ticket_type=api_payload_for_freshservice.get("type")
    )

    ticket_creation_result_text = ""
    freshservice_ticket_id_str = "N/A"
    status_text = "Open"  # Default text for status 2

    if created_ticket_info and "error" not in created_ticket_info:
        freshservice_ticket_id = created_ticket_info.get(
            "ticket", {}).get("id")
        freshservice_ticket_id_str = str(
            freshservice_ticket_id) if freshservice_ticket_id else "N/A"
        ticket_creation_result_text = f"Successfully created Freshservice Ticket ID: {freshservice_ticket_id_str}."
        ITServiceHelper.log_action(
            "chat_audit", f"Session ID: {session_id} | Freshservice Ticket {freshservice_ticket_id_str} created. Assigned to: {assigned_team_name} (ID: {assigned_group_id}). Problem Summary: {problem_summary}")
        ITServiceHelper.log_action(
            "escalation", f"Session ID: {session_id} | Freshservice Ticket ID: {freshservice_ticket_id_str} | Status: {fs_status} | Team: {assigned_team_name} (ID: {assigned_group_id}) | Category: {issue_type} | FS Type: {freshservice_ticket_type} | Assignment Method: {assignment_method_log} | RAG Justification: {rag_justification}")
        ITServiceHelper.send_escalation_email(
            # Use problem_summary for email context
            issue_type, freshservice_description, session_id, problem_summary,
            freshservice_ticket_id_str, assigned_team_name, status_text
        )
    else:
        error_details = created_ticket_info.get(
            "details", "Unknown error") if created_ticket_info else "No response from API"
        ticket_creation_result_text = f"Failed to create ticket. Error: {error_details}."
        ITServiceHelper.log_action(
            "error", f"Failed to create Freshservice ticket. Session: {session_id}. Details: {error_details}")
        ITServiceHelper.log_action(
            "escalation", f"Session ID: {session_id} | FAILED Freshservice Ticket Creation | Team: {assigned_team_name} (ID: {assigned_group_id}) | Category: {issue_type} | FS Type: {freshservice_ticket_type} | Assignment Method: {assignment_method_log} | RAG Justification: {rag_justification}")

    # Construct the structured response for the user
    if created_ticket_info and "error" not in created_ticket_info:
        # Format the success message as a markdown table for structured display
        ticket_result_parts = [
            "A new ticket has been created.",
            "Here are the details for your reference:",
            "| Field | Value |",
            "|---|---|",
            f"| Ticket ID | `{freshservice_ticket_id_str}` |",
            f"| Ticket Type | {freshservice_ticket_type} |",
            f"| Category | {issue_type} |",
            f"| Priority | {priority_map_numeric_to_text.get(fs_priority, str(fs_priority)).capitalize()} |",
            f"| Assigned To | {assigned_team_name} |",
            f"| Assignment Justification | {rag_justification} |",
            f"\nThe **{assigned_team_name}** team will now look into this for you.",
            "Is there anything else I can help you with today?"
        ]
    else:
        # Handle ticket creation failure in the user-facing message
        error_details_for_user = created_ticket_info.get(
            "details", "an unknown issue") if created_ticket_info else "communication with the ticketing system failed"
        ticket_result_parts = [  # This follows the "I am now creating..."
            "\nI encountered an issue while trying to create the ticket:",
            f"*   **Error:** {error_details_for_user}",
            f"*   **Intended Ticket Type:** {freshservice_ticket_type}",
            f"*   **Attempted Category:** {issue_type}",
            f"*   **Attempted Priority:** {priority_map_numeric_to_text.get(fs_priority, str(fs_priority)).capitalize()}",
            f"*   **Intended Assignment:** {assigned_team_name}",
            "\nI have logged the details of this attempt. Please try asking me to escalate again in a few moments, or contact IT support directly if the issue persists.",
            "\nIs there anything else I can help you with right now?"
        ]

    final_reply_parts = initial_info_parts + ticket_result_parts
    final_reply_content = "\n".join(final_reply_parts)
    ai_message = AIMessage(content=final_reply_content)
    ITServiceHelper.log_message_to_db(session_id, ai_message)
    # Clear ai_suggested_escalation_team_name after use in this node
    return {"messages": [ai_message], "transaction_outcome": None, "retrieved_context": state.get("retrieved_context"), "suggested_model_specifier": state.get("suggested_model_specifier"), "session_id": session_id, "ai_escalation_summary": None, "ai_suggested_escalation_team_name": None}
# --- END UPDATED escalation_node ---


def greeting_node(state: GraphState):
    """Handles simple greetings."""
    print("--- Calling Greeting Node ---")
    session_id = _get_session_id_from_state_or_fallback(state, "greeting_node")
    user_input = state['input']
    ai_reply_content = "Hi there! How can I help you with your IT support needs today?"
    ITServiceHelper.log_action(
        "chat_audit", f"Session ID: {session_id} | User: {user_input} | Bot (Greeting): {ai_reply_content}")
    ai_message = AIMessage(content=ai_reply_content)
    ITServiceHelper.log_message_to_db(session_id, ai_message)
    return {"messages": [ai_message], "transaction_outcome": None, "retrieved_context": state.get("retrieved_context"), "suggested_model_specifier": state.get("suggested_model_specifier"), "session_id": session_id, "ai_escalation_summary": None, "ai_suggested_escalation_team_name": None}


def fallback_node(state: GraphState):
    """Handles fallback cases."""
    print("--- Calling Fallback Node ---")
    session_id = _get_session_id_from_state_or_fallback(state, "fallback_node")
    user_input = state['input']
    ai_reply_content = "Sorry, I can only assist with IT support requests. Could you please clarify how I can help with that? Or is there anything else I can assist with?"
    ITServiceHelper.log_action(
        "chat_audit", f"Session ID: {session_id} | User: {user_input} | Bot (Fallback): {ai_reply_content}")
    ai_message = AIMessage(content=ai_reply_content)
    ITServiceHelper.log_message_to_db(session_id, ai_message)
    return {"messages": [ai_message], "transaction_outcome": None, "retrieved_context": state.get("retrieved_context"), "suggested_model_specifier": state.get("suggested_model_specifier"), "session_id": session_id, "ai_escalation_summary": None, "ai_suggested_escalation_team_name": None}

# --- Add Closing Node ---


def closing_node(state: GraphState):
    """Handles conversation closing remarks."""
    print("--- Calling Closing Node ---")
    session_id = _get_session_id_from_state_or_fallback(state, "closing_node")
    user_input = state['input']
    ai_reply_content = "You're welcome! Feel free to reach out if anything else comes up. Have a great day!"
    ITServiceHelper.log_action(
        "chat_audit", f"Session ID: {session_id} | User: {user_input} | Bot (Closing): {ai_reply_content}")
    ai_message = AIMessage(content=ai_reply_content)
    ITServiceHelper.log_message_to_db(session_id, ai_message)
    return {"messages": [ai_message], "transaction_outcome": None, "retrieved_context": state.get("retrieved_context"), "suggested_model_specifier": state.get("suggested_model_specifier"), "session_id": session_id, "ai_escalation_summary": None, "ai_suggested_escalation_team_name": None}

# --- MODIFIED call_planner ---


def call_planner(state: GraphState):
    """Invokes the planner LLM based on the latest user message AND previous AI message."""
    print("--- Calling Planner ---")
    # session_id for this planner invocation is taken from the state
    session_id = _get_session_id_from_state_or_fallback(state, "call_planner")
    messages_objects = state['messages']  # List of BaseMessage objects

    # Initialize outcomes for the new turn
    state['transaction_outcome'] = None
    state['suggested_model_specifier'] = 'default'  # Default model specifier
    # Keep existing retrieved_context if passed in, though planner doesn't use it
    state['ai_escalation_summary'] = None  # Reset for the new turn
    state['ai_suggested_escalation_team_name'] = None  # Reset for the new turn
    # session_id is already in state, and _get_session_id_from_state_or_fallback ensures it's there.
    retrieved_context = state.get("retrieved_context")

    # --- Get current user message and previous AI message ---
    current_user_message_content = ""
    previous_ai_message_content = "None"  # Default if no previous AI message

    if messages_objects:
        # Ensure the last message is from the user
        if isinstance(messages_objects[-1], HumanMessage):
            current_user_message_content = messages_objects[-1].content
            # Look for the message before the last user message (should be AI)
            if len(messages_objects) > 1 and isinstance(messages_objects[-2], AIMessage):
                previous_ai_message_content = messages_objects[-2].content
        else:
            print("Warning: Planner called but the last message wasn't HumanMessage.")
            # This should be the user's current input
            current_user_message_content = state.get('input', '')
    else:
        print("Error: Planner called with empty messages list.")
        return {"planner_decision": "fallback", "transaction_outcome": None, "retrieved_context": retrieved_context, "suggested_model_specifier": "default", "session_id": session_id, "ai_escalation_summary": None, "ai_suggested_escalation_team_name": None}

    if not current_user_message_content:
        print("Error: Planner has no current user input message content.")
        return {"planner_decision": "fallback", "transaction_outcome": None, "retrieved_context": retrieved_context, "suggested_model_specifier": "default", "session_id": session_id, "ai_escalation_summary": None, "ai_suggested_escalation_team_name": None}

    print(f"Planner Input - User: '{current_user_message_content}'")
    print(
        f"Planner Input - Previous AI: '{previous_ai_message_content[:100]}...'")

    try:
        formatted_prompt = planner_prompt.format_prompt(
            input=current_user_message_content,
            previous_ai_message=previous_ai_message_content
        )
        messages_for_llm = formatted_prompt.to_messages()
    except KeyError as format_err:
        print(
            f"Error formatting planner prompt (check variables in prompt template): {format_err}")
        traceback.print_exc()
        return {"planner_decision": "fallback", "transaction_outcome": None, "retrieved_context": retrieved_context, "suggested_model_specifier": "default", "session_id": session_id, "ai_escalation_summary": None, "ai_suggested_escalation_team_name": None}
    except Exception as format_err:
        print(f"Error formatting planner prompt: {format_err}")
        traceback.print_exc()
        return {"planner_decision": "fallback", "transaction_outcome": None, "retrieved_context": retrieved_context, "suggested_model_specifier": "default", "session_id": session_id, "ai_escalation_summary": None, "ai_suggested_escalation_team_name": None}

    original_decision_content = ""
    decision = "fallback"
    model_specifier = "default"

    try:
        original_planner = get_planner_agent()
        ai_message: AIMessage = original_planner.invoke(messages_for_llm)
        original_decision_content = ai_message.content.strip()
        parts = [part.strip()
                 for part in original_decision_content.split(',', 1)]

        if len(parts) == 2:
            decision_candidate = parts[0].lower()
            valid_decisions = ["transaction", "escalation",
                               "fallback", "greeting", "closing"]
            if decision_candidate in valid_decisions:
                decision = decision_candidate
            else:
                print(
                    f"Warning: Planner returned invalid decision category '{parts[0]}'. Defaulting to fallback.")
            model_specifier_candidate = parts[1]
            if '/' in model_specifier_candidate or model_specifier_candidate.lower() in ['groq', 'openai', 'default']:
                model_specifier = model_specifier_candidate
            else:
                print(
                    f"Warning: Planner returned potentially invalid model specifier '{model_specifier_candidate}'. Using default.")
        elif len(parts) == 1:
            decision_candidate = parts[0].lower()
            valid_decisions = ["transaction", "escalation",
                               "fallback", "greeting", "closing"]
            if decision_candidate in valid_decisions:
                decision = decision_candidate
        else:
            print(
                f"Warning: Planner output format unexpected: '{original_decision_content}'. Using defaults.")
    except Exception as e:
        print(f"Error invoking planner LLM: {e}")
        traceback.print_exc()
        ITServiceHelper.log_action(
            "error", f"Planner LLM error (Session: {session_id}): {e}\n{traceback.format_exc()}")

    print(
        f"Planner decision: {decision}, Suggested Model Specifier: {model_specifier}")
    return {"planner_decision": decision, "transaction_outcome": None, "retrieved_context": retrieved_context, "suggested_model_specifier": model_specifier, "session_id": session_id, "ai_escalation_summary": None, "ai_suggested_escalation_team_name": None}
# --- END MODIFIED call_planner ---


def transaction_route_decision(state: GraphState) -> str:
    """Determines the next node after the transaction node based on its outcome."""
    print(f"--- Full state entering transaction_route_decision: {state} ---")
    # Ensure session_id is available if needed for logging
    session_id = _get_session_id_from_state_or_fallback(
        state, "transaction_route_decision")
    outcome = state.get("transaction_outcome")
    print(
        f"--- Routing decision (Session: {session_id}): Read transaction_outcome as: {outcome} (type: {type(outcome)}) ---")

    if outcome == "escalate":
        print(
            f"--- Routing decision (Session: {session_id}): Returning 'escalate' ---")
        return "escalate"
    else:
        print(
            f"--- Routing decision (Session: {session_id}): Returning '__end__' (because outcome was not 'escalate') ---")
        return "__end__"


# --- Graph Workflow Definition ---
workflow = StateGraph(GraphState)
workflow.add_node("planner", call_planner)
workflow.add_node("transaction", transaction_node)
workflow.add_node("greeting", greeting_node)
workflow.add_node("escalation", escalation_node)
workflow.add_node("fallback", fallback_node)
workflow.add_node("closing", closing_node)  # Add closing node
workflow.set_entry_point("planner")
workflow.add_conditional_edges(
    "planner",
    lambda state: state.get("planner_decision", "fallback"),
    # Add edge to closing node
    {"transaction": "transaction", "escalation": "escalation",
     "greeting": "greeting", "fallback": "fallback", "closing": "closing"}
)
workflow.add_conditional_edges(
    "transaction",
    transaction_route_decision,
    {"escalate": "escalation", "__end__": "__end__"}
)
workflow.add_edge("greeting", "__end__")
workflow.add_edge("escalation", "__end__")
workflow.add_edge("fallback", "__end__")
workflow.add_edge("closing", "__end__")  # Closing node ends the graph flow
langgraph_app = workflow.compile()

# --- Flask Routes for Serving HTML ---


@app.route('/')
def index():
    # This route should now directly serve the chat page without checking authentication.
    return render_template('index.html')


@app.route('/login', methods=['GET'])
def login_page():
    return render_template('login.html')

# --- Flask Resources (API Endpoints) ---


class ChatResource(Resource):
    # @login_required # Login requirement is intentionally removed for chat
    def post(self):
        data = request.get_json()
        if not data or "message" not in data:
            return {"status": "error", "message": "Missing 'message' in request body"}, 400

        user_message_content = data.get("message", "").strip()
        payload_session_id = data.get("session_id")

        session_id_to_use: str
        session_history_key: str
        serializable_history: list

        if payload_session_id:
            session_id_to_use = str(payload_session_id).strip()
            session_history_key = f"chat_history_{session_id_to_use}"
            if session_history_key not in session:
                session[session_history_key] = []
                session.modified = True  # Mark session as modified
                print(
                    f"Initialized chat_history for payload-provided session ID: {session_id_to_use} using key {session_history_key}")
            serializable_history = session.get(session_history_key, [])
            ITServiceHelper.log_action(
                "chat_audit", f"Using payload-provided Session ID: {session_id_to_use}"
            )
        else:
            # Uses/creates Flask session based ID and default 'chat_history'
            session_id_to_use = get_current_session_id()
            session_history_key = 'chat_history'
            serializable_history = session.get(session_history_key, [])
            ITServiceHelper.log_action(
                "chat_audit", f"Using Flask-managed Session ID: {session_id_to_use}"
            )

        if not user_message_content:
            ITServiceHelper.log_action(
                "chat_audit", f"Session ID: {session_id_to_use} | Received empty message.")
            return {"status": "error", "message": "Empty message received"}, 400

        print(f"\n--- New Turn (Session: {session_id_to_use}) ---")
        print(f"User Message: {user_message_content}")

        user_message_obj = HumanMessage(content=user_message_content)
        ITServiceHelper.log_message_to_db(session_id_to_use, user_message_obj)

        print("--- Retrieving context for RAG ---")
        retrieval_query = user_message_content
        if serializable_history:  # Use the history corresponding to session_id_to_use
            try:
                if serializable_history and serializable_history[-1].get("type") == "ai":
                    retrieval_query = f"Previous AI response: {serializable_history[-1].get('content', '')}\nCurrent user query: {user_message_content}"
            except Exception:
                pass
        retrieved_context_str = retrieve_relevant_logs(retrieval_query)
        print(
            f"--- Retrieved context string (first 200 chars): {retrieved_context_str[:200]}... ---")

        try:
            current_chat_history_objects = [dict_to_message(
                msg_dict) for msg_dict in serializable_history]  # Use correct history
            print(
                f"DEBUG: Loaded history objects for session {session_id_to_use}: {current_chat_history_objects}")
        except Exception as e:
            print(
                f"Error deserializing chat history for session {session_id_to_use}: {e}")
            traceback.print_exc()
            ITServiceHelper.log_action(
                "error", f"History Deserialization Error (Session: {session_id_to_use}): {e}\n{traceback.format_exc()}")
            session[session_history_key] = []  # Clear the specific history
            session.modified = True
            return {"status": "error", "message": "Error loading conversation history. Please start again."}, 500

        current_chat_history_objects.append(user_message_obj)

        initial_state = {
            "input": user_message_content,
            "messages": current_chat_history_objects,
            "planner_decision": None,
            "transaction_outcome": None,
            "retrieved_context": retrieved_context_str,
            "suggested_model_specifier": "default",  # Initialize
            "session_id": session_id_to_use,  # Pass the determined session_id
            "ai_escalation_summary": None,  # Initialize for the new turn
            "ai_suggested_escalation_team_name": None  # Initialize for the new turn
        }

        try:
            final_state = langgraph_app.invoke(initial_state)

            print(f"--- Final Graph State (End of Turn) ---")
            final_messages_objects = final_state.get("messages", [])
            print(f"Final Messages Objects: {final_messages_objects}")

            full_ai_reply_content = ""

            if final_messages_objects and len(final_messages_objects) > len(current_chat_history_objects):
                last_message_object = final_messages_objects[-1]
                if isinstance(last_message_object, AIMessage):
                    full_ai_reply_content = last_message_object.content
                else:
                    print(
                        f"Warning: Expected last message to be AIMessage, but got {type(last_message_object)}")
                    full_ai_reply_content = str(last_message_object.content if hasattr(
                        last_message_object, 'content') else last_message_object)

                # --- Centralized History Serialization and Truncation ---
                serializable_final_history = [message_to_dict(msg) for msg in final_messages_objects]

                # Define a max history length to prevent session cookies from becoming too large
                MAX_HISTORY_IN_SESSION = 20 # Keeps the last 10 user/AI turns
                if len(serializable_final_history) > MAX_HISTORY_IN_SESSION:
                    print(f"Truncating session history from {len(serializable_final_history)} to {MAX_HISTORY_IN_SESSION} before saving to session.")
                    serializable_final_history = serializable_final_history[-MAX_HISTORY_IN_SESSION:]

                # Save the potentially truncated history back to the session
                session[session_history_key] = serializable_final_history
                session.modified = True
                print(f"Saved {len(serializable_final_history)} messages to session key '{session_history_key}'.")
                # --- End Centralized Logic ---

            elif not final_messages_objects:
                print("Error: Graph returned empty messages list.")
                ITServiceHelper.log_action(
                    "error", f"LangGraph Error: Empty messages list for Session ID: {session_id_to_use}")
                full_ai_reply_content = "Sorry, an internal error occurred processing your request (empty response)."
            else:
                print(
                    "Warning: Graph execution finished, but no new message was added to the state.")
                if final_messages_objects and current_chat_history_objects and \
                   final_messages_objects[-1].content == current_chat_history_objects[-1].content and \
                   type(final_messages_objects[-1]) == type(current_chat_history_objects[-1]):
                    full_ai_reply_content = "Sorry, I encountered an issue processing that. Could you try again?"
                    ITServiceHelper.log_action(
                        "error", f"LangGraph Error: No new message added for Session ID: {session_id_to_use}")
                    serializable_current_history = [message_to_dict(
                        msg) for msg in current_chat_history_objects]
                    # Save to correct history key
                    session[session_history_key] = serializable_current_history
                    session.modified = True
                else:
                    full_ai_reply_content = "An unexpected state occurred during processing."
                    ITServiceHelper.log_action(
                        "error", f"LangGraph Unexpected State (Session: {session_id_to_use}): Final messages {final_messages_objects}")
                    serializable_final_history = [message_to_dict(
                        msg) for msg in final_messages_objects]
                    # Save to correct history key
                    session[session_history_key] = serializable_final_history
                    session.modified = True

            print(f"Full AI Reply before splitting: {full_ai_reply_content}")

            # --- MODIFICATION: Prevent splitting of markdown tables ---
            # Check if the reply contains a markdown table. If so, don't split it.
            if "| Field" in full_ai_reply_content and "| Value" in full_ai_reply_content:
                reply_chunks = [full_ai_reply_content]
                print("--- Markdown table detected. Sending as a single chunk. ---")
            else:
                reply_chunks = split_message_into_chunks(full_ai_reply_content)
                print(
                    f"Split AI Reply into {len(reply_chunks)} chunks: {reply_chunks}")
            print(
                # type: ignore
                f"Session History Length for key '{session_history_key}' (Stored Dicts): {len(session.get(session_history_key, []))}")

            ai_message_db_id = None
            if final_messages_objects and isinstance(final_messages_objects[-1], AIMessage):
                # Attempt to get the ID of the last AI message logged for this session
                try:
                    # Query for the most recent AI message for this session_id
                    # This assumes the AIMessage in final_messages_objects[-1] is the one just logged.
                    last_ai_log_entry = db.session.query(ChatLog.id)\
                        .filter(ChatLog.session_id == session_id_to_use, ChatLog.message_type == 'ai')\
                        .order_by(ChatLog.timestamp.desc())\
                        .first()
                    if last_ai_log_entry:
                        ai_message_db_id = last_ai_log_entry.id
                except Exception as e:
                    print(
                        f"Error fetching last AI message ID for feedback: {e}")
                    ITServiceHelper.log_action(
                        "error", f"Error fetching AI message DB ID for feedback (Session: {session_id_to_use}): {e}")
            response_payload = {
                "status": "success", "replies": reply_chunks, "ai_message_db_id": ai_message_db_id}

            return response_payload, 200

        except Exception as e:
            print(f"Error during LangGraph invocation or processing: {e}")
            traceback.print_exc()
            ITServiceHelper.log_action(
                "error", f"LangGraph Invocation Error (Session: {session_id_to_use}): {e}\n{traceback.format_exc()}")
            error_message_content = "Internal error during request processing."
            error_message = AIMessage(content=error_message_content)
            ITServiceHelper.log_message_to_db(session_id_to_use, error_message)
            return {"status": "error", "replies": [error_message_content]}, 500


class VoiceChatResource(Resource):
    def post(self):
        if 'audio_file' not in request.files:
            return {"status": "error", "message": "No audio file part in the request"}, 400

        audio_file = request.files['audio_file']
        if audio_file.filename == '':
            return {"status": "error", "message": "No selected audio file"}, 400

        # Session ID can be sent as form data
        payload_session_id = request.form.get("session_id")

        # --- Session and History Management (similar to ChatResource) ---
        session_id_to_use: str
        session_history_key: str
        serializable_history: list

        if payload_session_id:
            session_id_to_use = str(payload_session_id).strip()
            session_history_key = f"chat_history_{session_id_to_use}"
            if session_history_key not in session:
                session[session_history_key] = []
                session.modified = True
            serializable_history = session.get(session_history_key, [])
        else:
            session_id_to_use = get_current_session_id()
            session_history_key = 'chat_history'
            serializable_history = session.get(session_history_key, [])

        ITServiceHelper.log_action(
            "chat_audit", f"VoiceChat: Using Session ID: {session_id_to_use}")

        # --- Speech-to-Text ---
        recognizer = sr.Recognizer()
        user_message_content = ""
        temp_audio_path = os.path.join(
            TEMP_AUDIO_DIR, f"{session_id_to_use}_input.wav")  # Save as WAV

        try:
            # Save uploaded file temporarily
            original_audio_path = os.path.join(
                TEMP_AUDIO_DIR, audio_file.filename)
            audio_file.save(original_audio_path)

            # Convert to WAV if not already (pydub handles various formats)
            audio = AudioSegment.from_file(original_audio_path)
            audio.export(temp_audio_path, format="wav")

            with sr.AudioFile(temp_audio_path) as source:
                audio_data = recognizer.record(source)
            user_message_content = recognizer.recognize_google(
                audio_data)  # Using Google Web Speech API
            ITServiceHelper.log_action(
                "chat_audit", f"VoiceChat (Session: {session_id_to_use}): STT result: '{user_message_content}'")
        except sr.UnknownValueError:
            ITServiceHelper.log_action(
                "error", f"VoiceChat (Session: {session_id_to_use}): STT - Google Web Speech API could not understand audio")
            return {"status": "error", "message": "Could not understand audio"}, 400
        except sr.RequestError as e:
            ITServiceHelper.log_action(
                "error", f"VoiceChat (Session: {session_id_to_use}): STT - Could not request results from Google Web Speech API; {e}")
            return {"status": "error", "message": f"STT service error: {e}"}, 500
        except Exception as e:
            ITServiceHelper.log_action(
                "error", f"VoiceChat (Session: {session_id_to_use}): Error processing audio file: {e}\n{traceback.format_exc()}")
            return {"status": "error", "message": f"Error processing audio: {e}"}, 500
        finally:
            # Clean up temporary files
            if 'original_audio_path' in locals() and os.path.exists(original_audio_path) and original_audio_path != temp_audio_path:
                os.remove(original_audio_path)
            if os.path.exists(temp_audio_path):
                os.remove(temp_audio_path)

        if not user_message_content:
            return {"status": "error", "message": "STT resulted in empty text"}, 400

        # --- Process with LangGraph (similar to ChatResource) ---
        # (This part is largely copied and adapted from ChatResource.post)
        user_message_obj = HumanMessage(content=user_message_content)
        ITServiceHelper.log_message_to_db(session_id_to_use, user_message_obj)

        retrieved_context_str = retrieve_relevant_logs(
            user_message_content)  # Simplified RAG query for voice

        current_chat_history_objects = [dict_to_message(
            msg_dict) for msg_dict in serializable_history]
        current_chat_history_objects.append(user_message_obj)

        initial_state = {
            "input": user_message_content, "messages": current_chat_history_objects,
            "planner_decision": None, "transaction_outcome": None,
            "retrieved_context": retrieved_context_str, "suggested_model_specifier": "default",
            "session_id": session_id_to_use, "ai_escalation_summary": None,
            "ai_suggested_escalation_team_name": None
        }

        try:
            final_state = langgraph_app.invoke(initial_state)
            final_messages_objects = final_state.get("messages", [])
            ai_reply_text = "Sorry, I encountered an issue."  # Default
            if final_messages_objects and isinstance(final_messages_objects[-1], AIMessage):
                ai_reply_text = final_messages_objects[-1].content
                serializable_final_history = [message_to_dict(
                    msg) for msg in final_messages_objects]
                session[session_history_key] = serializable_final_history
                session.modified = True

            ai_message_db_id_for_voice = None
            if final_messages_objects and isinstance(final_messages_objects[-1], AIMessage):
                try:
                    last_ai_log_entry_voice = db.session.query(ChatLog.id)\
                        .filter(ChatLog.session_id == session_id_to_use, ChatLog.message_type == 'ai')\
                        .order_by(ChatLog.timestamp.desc())\
                        .first()
                    if last_ai_log_entry_voice:
                        ai_message_db_id_for_voice = last_ai_log_entry_voice.id
                except Exception as e:
                    print(
                        f"Error fetching last AI message ID for voice feedback: {e}")
                    ITServiceHelper.log_action(
                        "error", f"Error fetching AI message DB ID for voice feedback (Session: {session_id_to_use}): {e}")

            # --- Clean AI reply for TTS ---
            cleaned_ai_reply_for_tts = ai_reply_text
            # Remove markdown-like bold/italics
            cleaned_ai_reply_for_tts = re.sub(
                r'\*\*(.*?)\*\*', r'\1', cleaned_ai_reply_for_tts)  # **bold**
            cleaned_ai_reply_for_tts = re.sub(
                r'\*(.*?)\*', r'\1', cleaned_ai_reply_for_tts)   # *italic*
            # __underline__ (less common in LLM output but good to have)
            cleaned_ai_reply_for_tts = re.sub(
                r'__(.*?)__', r'\1', cleaned_ai_reply_for_tts)
            cleaned_ai_reply_for_tts = re.sub(
                r'_(.*?)_', r'\1', cleaned_ai_reply_for_tts)    # _italic_
            # --- Text-to-Speech ---
            # tts = gTTS(text=ai_reply_text, lang='en')
            tts = gTTS(text=cleaned_ai_reply_for_tts, lang='en')
            response_audio_path = os.path.join(
                TEMP_AUDIO_DIR, f"{session_id_to_use}_response.mp3")
            tts.save(response_audio_path)

            # Return JSON with AI text and audio filename
            return {
                "status": "success",
                "user_transcribed_text": user_message_content,  # Text from backend STT
                "ai_text_reply": ai_reply_text,
                # Just the filename
                "ai_audio_filename": os.path.basename(response_audio_path)
            }, 200
            # Add ai_message_db_id to the response for voice chat as well
            response_payload_voice = {"status": "success", "user_transcribed_text": user_message_content, "ai_text_reply": ai_reply_text,
                                      "ai_audio_filename": os.path.basename(response_audio_path), "ai_message_db_id": ai_message_db_id_for_voice}
            return response_payload_voice, 200

        except Exception as e:
            ITServiceHelper.log_action(
                "error", f"VoiceChat (Session: {session_id_to_use}): LangGraph or TTS error: {e}\n{traceback.format_exc()}")
            return {"status": "error", "message": f"Error in processing or generating speech: {e}", "ai_text_reply": "Sorry, an error occurred."}, 500
        finally:
            if 'response_audio_path' in locals() and os.path.exists(response_audio_path):
                # Consider if you want to delete immediately or have a cleanup job
                # For simplicity here, we don't delete immediately as send_file needs it.
                # A background task could clean up old files in TEMP_AUDIO_DIR.
                pass


@app.route('/api/audio/<filename>')
def serve_audio(filename):
    """Serves an audio file from the temporary audio directory."""
    # Basic security: prevent directory traversal
    if '..' in filename or filename.startswith('/'):
        return "Invalid filename", 400
    try:
        # Send for playback
        return send_file(os.path.join(TEMP_AUDIO_DIR, filename), as_attachment=False)
    except FileNotFoundError:
        return "Audio file not found.", 404


class LoginResource(Resource):
    def post(self):
        data = request.get_json()
        if not data:
            return {"status": "error", "message": "Request body is missing"}, 400
        username = data.get("username")
        password = data.get("password")

        stmt = select(User).where(User.username == username)
        user = db.session.execute(stmt).scalar_one_or_none()

        if user and user.check_password(password):
            session.clear()
            session["authenticated"] = True
            session["username"] = username
            session["user_id"] = user.id
            session["role"] = user.role
            session["login_time"] = datetime.now().isoformat()
            session["session_id"] = str(uuid.uuid4())
            session["chat_history"] = []
            session.modified = True
            ITServiceHelper.log_action(
                "login", f"Session ID: {session['session_id']} | User '{username}' logged in from {request.remote_addr}")
            return {"status": "success", "session_id": session["session_id"], "username": username, "role": user.role}, 200
        else:
            ITServiceHelper.log_action(
                "login", f"Failed login attempt for user '{username}' from {request.remote_addr}")
            return {"status": "error", "message": "Invalid credentials"}, 401


class LogoutResource(Resource):
    # @login_required # Not strictly necessary here, as we're clearing the session anyway.
    def post(self):
        session_id = session.get("session_id")
        username = session.get("username", "unknown")
        if session.get("authenticated"):
            ITServiceHelper.log_action(
                "login", f"Session ID: {session_id} | User '{username}' logged out")
        session.clear()
        return {"status": "success", "message": "Logged out successfully"}, 200


class TicketListResource(Resource):
    @login_required
    def get(self):
        if not session.get("authenticated"):
            return {"status": "error", "message": "Unauthorized"}, 403
        # This endpoint is now informational as Freshservice is the source of truth.
        # Listing all tickets from Freshservice might require pagination and different API calls.
        ITServiceHelper.log_action(
            "info", "TicketListResource GET: Local ticket listing is deprecated. Use Freshservice.")
        return {"status": "info", "message": "Ticket listing is now managed via Freshservice. This endpoint is deprecated as direct listing from Freshservice is not implemented here."}, 200


class TicketDetailResource(Resource):
    @login_required
    def get(self, ticket_id):  # ticket_id here is the Freshservice ticket ID
        if not session.get("authenticated"):
            return {"status": "error", "message": "Unauthorized"}, 403

        fs_ticket_data = get_ticket_from_freshservice(ticket_id)

        if fs_ticket_data:
            if "error" in fs_ticket_data:
                if fs_ticket_data["error"] == "Ticket not found in Freshservice.":
                    return {"status": "error", "message": "Ticket not found in Freshservice"}, 404
                return {"status": "error", "message": f"Error fetching from Freshservice: {fs_ticket_data.get('details', fs_ticket_data['error'])}"}, 500
            return {"status": "success", "ticket": fs_ticket_data}, 200
        else:
            return {"status": "error", "message": "Failed to retrieve ticket details from Freshservice due to an internal error."}, 500


class TicketsBySessionResource(Resource):
    @login_required
    def get(self, session_id):
        if not session.get("authenticated"):
            return {"status": "error", "message": "Unauthorized"}, 403
        # This is deprecated as Freshservice tickets aren't directly queryable by your app's session_id
        # without additional mapping logic.
        ITServiceHelper.log_action(
            "info", f"TicketsBySessionResource GET for {session_id}: Deprecated. Use Freshservice.")
        return {"status": "info", "message": "Fetching tickets by session ID is deprecated. Please use Freshservice."}, 200


class TicketUpdateResource(Resource):
    @login_required
    @role_required('admin')
    def put(self, ticket_id):
        if not session.get("authenticated"):
            return {"status": "error", "message": "Unauthorized"}, 403
        # Ticket updates should be done via Freshservice API or UI.
        # The provided Freshservice API is for GET/POST, not PUT for updates.
        ITServiceHelper.log_action(
            "info", f"TicketUpdateResource PUT for {ticket_id}: Deprecated. Use Freshservice.")
        return {"status": "info", "message": "Ticket updates should be performed via Freshservice. This endpoint is deprecated."}, 405


class TicketDeleteResource(Resource):
    @login_required
    @role_required('admin')
    def delete(self, ticket_id):
        if not session.get("authenticated"):
            return {"status": "error", "message": "Unauthorized"}, 403
        # Ticket deletions should be done via Freshservice API or UI.
        ITServiceHelper.log_action(
            "info", f"TicketDeleteResource DELETE for {ticket_id}: Deprecated. Use Freshservice.")
        return {"status": "info", "message": "Ticket deletions should be performed via Freshservice. This endpoint is deprecated."}, 405


class FeedbackResource(Resource):
    # @login_required # Consider if feedback should only be from logged-in users
    def post(self):
        data = request.get_json()
        if not data:
            return {"status": "error", "message": "Request body is missing"}, 400

        session_id = data.get("session_id")
        # ID of the ChatLog entry for the AI message
        chat_log_id = data.get("ai_message_db_id")
        # e.g., "thumb_up", "thumb_down"
        feedback_type = data.get("feedback_type")
        comment = data.get("comment")
        rating_value = data.get("rating_value")

        # Placeholder for RAG document ID - you'll need to populate this in your actual feedback submission from frontend!
        rag_document_ids = data.get("rag_document_ids", [])

        if not session_id or not feedback_type:
            return {"status": "error", "message": "Missing required feedback fields (session_id, feedback_type)"}, 400

        # Validate chat_log_id if provided
        if chat_log_id:
            try:
                chat_log_id = int(chat_log_id)
            except ValueError:
                return {"status": "error", "message": "Invalid ai_message_db_id format."}, 400

        user_id = session.get("user_id")  # Get user_id if user is logged in

        try:
            feedback_entry = FeedbackLog(
                session_id=session_id,
                chat_log_id=chat_log_id,
                user_id=user_id,
                feedback_type=feedback_type,
                comment=comment,
                rating_value=rating_value if rating_value is not None else None,
                rag_document_ids=json.dumps(rag_document_ids)
            )
            db.session.add(feedback_entry)
            db.session.commit()
            ITServiceHelper.log_action(
                "chat_audit", f"Feedback received for session {session_id}, AI Msg ID: {chat_log_id}, Type: {feedback_type}")
            return {"status": "success", "message": "Feedback submitted successfully."}, 201
        except SQLAlchemyError as e:
            db.session.rollback()
            ITServiceHelper.log_action(
                "error", f"Database error submitting feedback for session {session_id}: {e}")
            return {"status": "error", "message": "Failed to submit feedback due to a database error."}, 500

# --- New Resource: WizzyQueriesResource ---
class WizzyQueriesResource(Resource):
    # Decide if authentication is needed for this endpoint.
    # If only authenticated users should see Wizzy's queries, uncomment @login_required.
    # @login_required
    def get(self):
        limit = request.args.get('limit', 20, type=int)
        offset = request.args.get('offset', 0, type=int)

        if limit <= 0 or limit > 100: # Enforce reasonable limits
            return {"status": "error", "message": "Limit must be between 1 and 100"}, 400
        if offset < 0:
            return {"status": "error", "message": "Offset cannot be negative"}, 400

        try:
            with app.app_context():
                # Query for AI messages (Wizzy's responses/queries)
                # Order by timestamp descending to get most recent first
                ai_messages = db.session.query(ChatLog)\
                    .filter(ChatLog.message_type == 'ai')\
                    .order_by(ChatLog.timestamp.desc())\
                    .limit(limit)\
                    .offset(offset)\
                    .all()

                # Convert ChatLog objects to a list of dictionaries for JSON serialization
                results = []
                for msg in ai_messages:
                    results.append({
                        "id": msg.id,
                        "session_id": msg.session_id,
                        "user_id": msg.user_id, # Can be null if user was not logged in
                        "content": msg.content,
                        "tool_calls": json.loads(msg.tool_calls) if msg.tool_calls else None,
                        "tool_call_id": msg.tool_call_id,
                        "timestamp": msg.timestamp.isoformat() # Convert datetime to ISO format string
                    })

                ITServiceHelper.log_action("chat_audit", f"Retrieved {len(results)} recent AI messages (Wizzy's queries) from DB.")
                return {"status": "success", "data": results}, 200

        except SQLAlchemyError as e:
            ITServiceHelper.log_action("error", f"Database error retrieving Wizzy's queries: {e}")
            return {"status": "error", "message": "Database error retrieving queries."}, 500
        except Exception as e:
            ITServiceHelper.log_action("error", f"Unexpected error retrieving Wizzy's queries: {e}")
            return {"status": "error", "message": "An unexpected error occurred."}, 500

# --- API Route Definitions ---
api.add_resource(LoginResource, "/api/login")
api.add_resource(LogoutResource, "/api/logout")
api.add_resource(ChatResource, "/api/chat")
# New endpoint for voice
api.add_resource(VoiceChatResource, "/api/voice_chat")
api.add_resource(TicketListResource, "/api/tickets")  # Informational
# Uses Freshservice ticket ID
api.add_resource(TicketDetailResource, "/api/tickets/<string:ticket_id>")
api.add_resource(TicketsBySessionResource,
                 "/api/tickets/by-session/<string:session_id>")  # Informational
api.add_resource(FeedbackResource, "/api/feedback")  # New feedback endpoint
# New endpoint for Wizzy's queries
api.add_resource(WizzyQueriesResource, "/api/wizzy_queries")
# api.add_resource(TicketUpdateResource, "/api/tickets/<string:ticket_id>") # Commented out
# api.add_resource(TicketDeleteResource, "/api/tickets/<string:ticket_id>") # Commented out

# --- RAG Population Logic (Moved from populate_vector_store.py) ---

LAST_RAG_POPULATION_TIMESTAMP_FILE = os.path.join(
    log_dir, "last_rag_population_timestamp.txt")
RAG_POPULATION_INTERVAL_DAYS = 7
FEEDBACK_ANALYSIS_TIMESTAMP_FILE = os.path.join(
    log_dir, "last_feedback_analysis_timestamp.txt")
FEEDBACK_ANALYSIS_INTERVAL_DAYS = 7  # Run weekly
KNOWLEDGE_BASE_PATH = "knowledge_base_docs"  # Directory for KB files


def _process_chat_logs_for_rag(app_context, vector_store_instance, embedding_model_instance):
    """Processes chat logs and adds them to the vector store."""
    # This function seems to add chat logs without clearing old ones.
    ITServiceHelper.log_action(
        "rag_population", "Starting chat log processing for RAG...")
    try:  # Ensure app.app_context() is used
        with app.app_context():
            # Fetch chat logs - adjust query as needed
            # PostgreSQL uses STRING_AGG instead of GROUP_CONCAT.
            # The E'\n' is used for newline character in PostgreSQL.
            # Added ORDER BY timestamp within STRING_AGG to ensure messages are in chronological order within each conversation.
            query_str = """
          SELECT 
              session_id, 
              STRING_AGG(message_type || ': ' || content, E'\n' ORDER BY timestamp) as conversation 
          FROM chat_log 
          GROUP BY session_id 
          ORDER BY MAX(timestamp) DESC LIMIT 1000"""
            query = text(query_str)
            results = db.session.execute(query).mappings().all()

            documents = []
            metadatas = []
            ids = []
            processed_count = 0

            for row in results:
                conversation_text = row['conversation']
                session_id_val = row['session_id']
                # Basic filter for meaningful conversations
                if conversation_text and len(conversation_text) > 50:
                    doc_id = f"chat_{session_id_val}"
                    # Ensure doc_id is unique if processing multiple times or if session_id isn't globally unique for this purpose
                    # For simplicity, we assume session_id is unique enough here for a limited set of logs.
                    # If re-populating, ChromaDB handles updates if IDs match, or use unique IDs.

                    # Simple chunking: treat each conversation as one document for now
                    # For very long conversations, consider splitting them further.
                    documents.append(conversation_text)
                    metadatas.append(
                        {"source_type": "chat_log", "session_id": session_id_val})
                    ids.append(doc_id)
                    processed_count += 1

            if ids:  # Check if there are any documents to add
                # Batch processing for chat logs
                for i in range(0, len(ids), RAG_BATCH_SIZE):
                    batch_documents = documents[i:i+RAG_BATCH_SIZE]
                    batch_metadatas = metadatas[i:i+RAG_BATCH_SIZE]
                    batch_ids = ids[i:i+RAG_BATCH_SIZE]
                    ITServiceHelper.log_action(
                        "rag_population", f"Preparing batch of {len(batch_ids)} chat log conversations for RAG...")
                    embeddings = embedding_model_instance.encode(
                        batch_documents).tolist()
                    vector_store_instance.add(
                        embeddings=embeddings, documents=batch_documents, metadatas=batch_metadatas, ids=batch_ids)
                ITServiceHelper.log_action(
                    "rag_population", f"Chat log batch added to vector store. Processed {processed_count} conversations.")
            else:
                ITServiceHelper.log_action(
                    "rag_population", "No new or suitable chat logs found to process for RAG.")

    except OperationalError as db_op_err:
        ITServiceHelper.log_action(
            "error", f"RAG Population: Database operational error during chat log processing: {db_op_err}. Ensure DB is accessible.")
    except Exception as e:
        ITServiceHelper.log_action(
            "error", f"RAG Population: Error processing chat logs: {e}\n{traceback.format_exc()}")


def _process_kb_documents_for_rag(vector_store_instance, embedding_model_instance):
    """Processes knowledge base documents and adds them to the vector store."""
    ITServiceHelper.log_action(
        "rag_population", "Starting Knowledge Base document processing for RAG...")
    kb_path = KNOWLEDGE_BASE_PATH
    if not os.path.exists(kb_path) or not os.path.isdir(kb_path):
        ITServiceHelper.log_action(
            "rag_population", f"Knowledge base directory '{kb_path}' not found. Skipping KB processing.")
        return

    supported_extensions = ('.txt', '.md', '.pdf', '.xlsx',
                            '.url', '.json')  # Added .json
    all_documents = []
    all_metadatas = []
    all_ids = []
    total_files_processed = 0

    total_chunks_added_to_store = 0

    # Clear existing file-based KB documents
    try:
        ITServiceHelper.log_action(
            "rag_population", f"Attempting to delete existing file-based KB documents (source_type 'kb_document') from collection '{CHROMA_COLLECTION_NAME}'...")
        existing_kb_docs = vector_store_instance.get(
            where={"source_type": "kb_document"}, include=[])
        if existing_kb_docs and existing_kb_docs['ids']:
            vector_store_instance.delete(ids=existing_kb_docs['ids'])
            ITServiceHelper.log_action(
                "rag_population", f"Deleted {len(existing_kb_docs['ids'])} existing file-based KB documents.")
    except Exception as e:
        ITServiceHelper.log_action(
            "error", f"RAG Population: Error deleting existing file-based KB documents: {e}. Proceeding.")

    # Clear existing web-based KB documents
    try:
        ITServiceHelper.log_action(
            "rag_population", f"Attempting to delete existing web-based KB documents (source_type 'kb_web_content') from collection '{CHROMA_COLLECTION_NAME}'...")
        existing_web_docs = vector_store_instance.get(
            where={"source_type": "kb_web_content"}, include=[])
        if existing_web_docs and existing_web_docs['ids']:
            vector_store_instance.delete(ids=existing_web_docs['ids'])
            ITServiceHelper.log_action(
                "rag_population", f"Deleted {len(existing_web_docs['ids'])} existing web-based KB documents.")
    except Exception as e:
        ITServiceHelper.log_action(
            "error", f"RAG Population: Error deleting existing web-based KB documents: {e}. Proceeding.")

    for filename in os.listdir(kb_path):
        filepath = os.path.join(kb_path, filename)
        # Skip temporary Excel files
        if filename.startswith('~$'):
            ITServiceHelper.log_action(
                "rag_population", f"  Skipping temporary Excel file: {filename}")
            continue

        if os.path.isfile(filepath) and filename.lower().endswith(supported_extensions):
            ITServiceHelper.log_action(
                "rag_population", f"  Processing KB file: {filename}")
            total_files_processed += 1
            try:
                file_chunks = []
                base_metadata = {  # Default for file-based documents
                    "source_type": "kb_document",
                    "filename": filename,
                    "doc_title": os.path.splitext(filename)[0].replace("_", " ").title()
                }

                if filename.lower().endswith(('.txt', '.md')):
                    with open(filepath, 'r', encoding='utf-8') as f:
                        content = f.read()
                    file_chunks = [chunk.strip() for chunk in content.split(
                        '\n\n') if chunk.strip()]
                    if not file_chunks and content.strip():
                        file_chunks = [content.strip()]
                elif filename.lower().endswith('.pdf'):
                    reader = PdfReader(filepath)
                    for i, page in enumerate(reader.pages):
                        page_text = page.extract_text()
                        if page_text:
                            file_chunks.append(
                                f"Page {i+1}: {page_text.strip()}")
                elif filename.lower().endswith('.xlsx'):
                    excel_file = pd.read_excel(filepath, sheet_name=None)
                    for sheet_name, df in excel_file.items():
                        # Corrected: Use sheet_name for safe ID generation part, not sheet_name_original
                        sheet_name_safe = re.sub(r'\W+', '_', sheet_name)
                        if df.empty:
                            ITServiceHelper.log_action(
                                "rag_population", f"    Sheet '{sheet_name}' in {filename} is empty. Skipping.")
                            continue

                        # Iterate over rows for finer-grained chunks
                        for row_idx, row in df.iterrows():
                            row_values = [str(row[col]) if pd.notna(
                                row[col]) else "" for col in df.columns]
                            row_content_parts = []
                            for col_name, cell_value in zip(df.columns, row_values):
                                if cell_value:  # Only include non-empty cells in the string
                                    row_content_parts.append(
                                        f"{col_name}: {cell_value}")

                            if not row_content_parts:  # Skip entirely empty parsed rows
                                continue

                            file_chunks.append({"content": f"From Excel file '{filename}', sheet '{sheet_name}', row {row_idx + 1}: " + "; ".join(
                                row_content_parts), "sheet_name": sheet_name, "row_index": row_idx + 1})
                elif filename.lower().endswith('.url'):
                    try:
                        with open(filepath, 'r', encoding='utf-8') as f:
                            url = f.readline().strip()
                        if not url or not url.startswith(('http://', 'https://')):
                            ITServiceHelper.log_action(
                                "warning", f"RAG Population: Invalid or empty URL in file {filename}: '{url}'. Skipping.")
                            continue

                        ITServiceHelper.log_action(
                            "rag_population", f"    Fetching content from URL: {url}")
                        # Use the aliased requests for RAG
                        response = rag_requests.get(url, timeout=30, headers={
                                                    'User-Agent': 'Mozilla/5.0'})
                        response.raise_for_status()

                        soup = BeautifulSoup(response.content, 'html.parser')

                        # Basic text extraction, can be improved
                        web_text_content = soup.get_text(
                            separator='\n', strip=True)

                        if not web_text_content:
                            ITServiceHelper.log_action(
                                "warning", f"RAG Population: No text content extracted from URL {url}. Skipping.")
                            continue

                        # Update base_metadata for web content
                        base_metadata["source_type"] = "kb_web_content"
                        base_metadata["original_url"] = url
                        base_metadata["doc_title"] = soup.title.string.strip(
                        ) if soup.title and soup.title.string else url

                        # Simple chunking by paragraphs (double newline)
                        file_chunks = [chunk.strip() for chunk in web_text_content.split(
                            '\n\n') if chunk.strip()]
                        if not file_chunks and web_text_content.strip():
                            file_chunks = [web_text_content.strip()]

                    except rag_requests.exceptions.RequestException as req_err:
                        ITServiceHelper.log_action(
                            "error", f"RAG Population: Error fetching URL {url} from {filename}: {req_err}")
                        continue
                    except Exception as web_err:
                        ITServiceHelper.log_action(
                            "error", f"RAG Population: Error processing URL file {filename}: {web_err}")
                        continue
                elif filename.lower().endswith('.json'):
                    with open(filepath, 'r', encoding='utf-8') as f:
                        json_data = json.load(f)
                    if isinstance(json_data, list):
                        for item in json_data:
                            question = item.get("question", "")
                            answer = item.get("answer", "")
                            if question and answer:
                                # Create a chunk for each Q&A pair
                                file_chunks.append({
                                    "content": f"Question: {question}\nAnswer: {answer}",
                                    "section": item.get("section", "General"),
                                    "source_file": item.get("source", filename)
                                })
                    else:
                        ITServiceHelper.log_action(
                            "warning", f"RAG Population: JSON file {filename} is not a list of objects. Skipping.")
                        continue

                for i, chunk_info in enumerate(file_chunks):
                    chunk_content = chunk_info if isinstance(
                        chunk_info, str) else chunk_info.get("content", "")
                    if not chunk_content:
                        continue  # Skip empty chunks

                    doc_id_prefix = "kb_url" if base_metadata["source_type"] == "kb_web_content" else "kb_file"
                    # Sanitize filename for ID generation
                    safe_filename = re.sub(
                        r'[^a-zA-Z0-9_-]', '_', os.path.splitext(filename)[0])
                    # Corrected: Use sheet_name for sheet_part ID generation
                    safe_sheet_name_for_id = re.sub(r'\W+', '_', chunk_info.get('sheet_name', '')) if isinstance(
                        chunk_info, dict) and chunk_info.get('sheet_name') else ""
                    # Include sheet_name and row_index in ID for Excel chunks
                    sheet_part = f"_{safe_sheet_name_for_id}" if safe_sheet_name_for_id else ""
                    row_part = f"_row_{chunk_info.get('row_index')}" if isinstance(
                        chunk_info, dict) and chunk_info.get('row_index') is not None else ""
                    doc_id = f"{doc_id_prefix}_{safe_filename}{sheet_part}{row_part}_{i}".replace(
                        " ", "_").replace("__", "_")
                    doc_metadata = base_metadata.copy()

                    all_documents.append(chunk_content)
                    
                    # Add specific metadata from the chunk_info dict if it exists
                    if isinstance(chunk_info, dict):
                        if chunk_info.get('sheet_name'): # Excel specific
                            doc_metadata["source_type"] = "kb_document_excel_row"
                            doc_metadata["sheet_name"] = chunk_info["sheet_name"]
                            doc_metadata["row_index"] = chunk_info["row_index"]
                        if chunk_info.get('section'): # JSON specific
                             doc_metadata["section"] = chunk_info["section"]
                        if chunk_info.get('source_file'): # JSON specific
                             doc_metadata["source_file"] = chunk_info["source_file"]
                    all_metadatas.append(doc_metadata)
                    all_ids.append(doc_id)

            except Exception as e:
                ITServiceHelper.log_action(
                    "error", f"RAG Population: Error processing file {filename}: {e}")

    if all_ids:  # Check if there are any documents to add
        for i in range(0, len(all_ids), RAG_BATCH_SIZE):
            batch_documents = all_documents[i:i+RAG_BATCH_SIZE]
            batch_metadatas = all_metadatas[i:i+RAG_BATCH_SIZE]
            batch_ids = all_ids[i:i+RAG_BATCH_SIZE]
            ITServiceHelper.log_action(
                "rag_population", f"Preparing batch of {len(batch_ids)} KB document chunks for RAG...")
            embeddings = embedding_model_instance.encode(
                batch_documents).tolist()
            vector_store_instance.add(
                embeddings=embeddings, documents=batch_documents, metadatas=batch_metadatas, ids=batch_ids)
            total_chunks_added_to_store += len(batch_ids)
        ITServiceHelper.log_action(
            "rag_population", f"KB document batches added to vector store. Total chunks: {total_chunks_added_to_store}")
    ITServiceHelper.log_action(
        "rag_population", f"Knowledge Base Processing Complete. Processed {total_files_processed} files, added {total_chunks_added_to_store} chunks to vector store.")


def run_rag_population_task():
    """Main function to trigger RAG population for chat logs and KB documents."""
    global vector_store, embedding_model  # Use the globally initialized RAG components
    if not vector_store or not embedding_model:
        ITServiceHelper.log_action(
            "error", "RAG components (vector_store or embedding_model) not initialized. Skipping RAG population.")
        return
    ITServiceHelper.log_action(
        "rag_population", "RAG Population Task Started.")
    _process_chat_logs_for_rag(
        app.app_context(), vector_store, embedding_model)
    _process_kb_documents_for_rag(vector_store, embedding_model)
    ITServiceHelper.log_action(
        "rag_population", "RAG Population Task Finished.")
    # Update timestamp file
    with open(LAST_RAG_POPULATION_TIMESTAMP_FILE, "w") as f:
        f.write(datetime.now().isoformat())
    ITServiceHelper.log_action(
        "rag_population", f"Updated RAG population timestamp: {datetime.now().isoformat()}")


def run_feedback_analysis_pipeline():
    """
    Analyzes feedback and updates document ratings.
    This is a simplified version. A production system might use more sophisticated scoring.
    """
    ITServiceHelper.log_action(
        "feedback_analysis", "Feedback Analysis Pipeline Started.")
    try:
        with app.app_context():
            # Get feedback processed since last run, or all feedback if first time
            # For simplicity, we'll process all feedback each time in this example.
            # A more advanced version would track processed feedback IDs.
            feedbacks = db.session.query(FeedbackLog).order_by(
                FeedbackLog.timestamp.asc()).all()
            if not feedbacks:
                ITServiceHelper.log_action(
                    "feedback_analysis", "No feedback entries found to process.")
                return

            ITServiceHelper.log_action(
                "feedback_analysis", f"Processing {len(feedbacks)} feedback entries.")

            updated_doc_ids = set()

            for feedback_item in feedbacks:
                if not feedback_item.rag_document_ids:
                    continue  # Skip feedback not linked to RAG documents

                try:
                    doc_ids_from_feedback = json.loads(
                        feedback_item.rag_document_ids)
                    if not isinstance(doc_ids_from_feedback, list):
                        ITServiceHelper.log_action(
                            "warning", f"Feedback Analysis: rag_document_ids for feedback {feedback_item.id} is not a list. Skipping.")
                        continue
                except json.JSONDecodeError:
                    ITServiceHelper.log_action(
                        "warning", f"Feedback Analysis: Could not parse rag_document_ids for feedback {feedback_item.id}. Value: '{feedback_item.rag_document_ids}'. Skipping.")
                    continue

                for doc_id in doc_ids_from_feedback:
                    # Basic validation
                    if not doc_id or not isinstance(doc_id, str):
                        continue

                    rating_entry = db.session.query(
                        DocumentRating).filter_by(document_id=doc_id).first()
                    if not rating_entry:
                        rating_entry = DocumentRating(document_id=doc_id)
                        db.session.add(rating_entry)

                    if feedback_item.feedback_type == "thumb_up":
                        rating_entry.positive_feedback_count += 1
                    elif feedback_item.feedback_type == "thumb_down":
                        rating_entry.negative_feedback_count += 1

                    # Simple scoring: (positive - negative)
                    # A more robust score might use Wilson score interval or decay old feedback.
                    rating_entry.current_score = rating_entry.positive_feedback_count - \
                        rating_entry.negative_feedback_count
                    updated_doc_ids.add(doc_id)

            db.session.commit()
            ITServiceHelper.log_action(
                "feedback_analysis", f"Feedback Analysis Pipeline: Updated ratings for {len(updated_doc_ids)} documents.")

    except Exception as e:
        db.session.rollback()
        ITServiceHelper.log_action(
            "error", f"Feedback Analysis Pipeline Error: {e}\n{traceback.format_exc()}")
    finally:
        ITServiceHelper.log_action(
            "feedback_analysis", "Feedback Analysis Pipeline Finished.")


# --- Application Entry Point ---
if __name__ == "__main__":
    # --- Configuration Verification ---
    print("--- Verifying Loaded Configuration ---")
    print(f"OPENAI_API_KEY loaded: {'Yes' if Config.OPENAI_API_KEY else 'No - NOT FOUND'}")
    # For debugging, you can uncomment the next line to see the start of the key.
    # Be careful not to commit or share logs with your full API key.
    # print(f"  - Key starts with: {Config.OPENAI_API_KEY[:8] if Config.OPENAI_API_KEY else 'N/A'}")
    print(f"OPENAI_MODEL loaded: {Config.OPENAI_MODEL or 'Not Set - Using Default'}")
    print("------------------------------------")
    with app.app_context():
        try:
            inspector = inspect(db.engine)
            existing_tables = inspector.get_table_names()
            required_tables = [  # type: ignore
                # Exclude 'ticket'
                table.name for table in ModelsBase.metadata.tables.values() if table.name != 'ticket']
            missing_tables = [
                tbl for tbl in required_tables if tbl not in existing_tables]

            if missing_tables:
                print(
                    f"Creating missing database tables: {', '.join(missing_tables)}...")
                # Create only the tables associated with the imported Base, excluding 'ticket' if it was in Base
                # ModelsBase.metadata.create_all(bind=db.engine, tables=[ModelsBase.metadata.tables[t] for t in missing_tables])
                # Simpler: create all tables defined in ModelsBase (which should no longer include Ticket)
                ModelsBase.metadata.create_all(bind=db.engine)
                print("Database tables created/updated.")
            else:
                print(
                    "Database tables (excluding 'ticket') already exist or are not managed by this app.")
        except Exception as e:
            print(f"Error during DB table check/creation: {e}")
            traceback.print_exc()
        # --- Weekly RAG Population Scheduler ---
        try:
            should_run_rag_population = False
            if not os.path.exists(LAST_RAG_POPULATION_TIMESTAMP_FILE):
                ITServiceHelper.log_action(
                    "rag_population", "No previous RAG population timestamp found. Running population.")
                should_run_rag_population = True
            else:
                with open(LAST_RAG_POPULATION_TIMESTAMP_FILE, "r") as f:
                    last_run_iso = f.read().strip()
                last_run_time = datetime.fromisoformat(last_run_iso)
                if datetime.now() - last_run_time > timedelta(days=RAG_POPULATION_INTERVAL_DAYS):
                    ITServiceHelper.log_action(
                        "rag_population", f"Last RAG population was on {last_run_iso}. Interval of {RAG_POPULATION_INTERVAL_DAYS} days has passed. Running population.")
                    should_run_rag_population = True
                else:
                    ITServiceHelper.log_action(
                        "rag_population", f"Last RAG population on {last_run_iso} is still within the {RAG_POPULATION_INTERVAL_DAYS}-day interval. Skipping.")

            if should_run_rag_population:
                run_rag_population_task()
        except Exception as e:
            ITServiceHelper.log_action(
                "error", f"Error during RAG population scheduling check: {e}\n{traceback.format_exc()}")

        # --- Weekly Feedback Analysis Scheduler ---
        try:
            should_run_feedback_analysis = False
            if not os.path.exists(FEEDBACK_ANALYSIS_TIMESTAMP_FILE):
                ITServiceHelper.log_action(
                    "feedback_analysis", "No previous feedback analysis timestamp. Running analysis.")
                should_run_feedback_analysis = True
            else:
                with open(FEEDBACK_ANALYSIS_TIMESTAMP_FILE, "r") as f:
                    last_analysis_iso = f.read().strip()
                last_analysis_time = datetime.fromisoformat(last_analysis_iso)
                if datetime.now() - last_analysis_time > timedelta(days=FEEDBACK_ANALYSIS_INTERVAL_DAYS):
                    ITServiceHelper.log_action(
                        "feedback_analysis", f"Last feedback analysis on {last_analysis_iso}. Interval passed. Running analysis.")
                    should_run_feedback_analysis = True
            if should_run_feedback_analysis:
                run_feedback_analysis_pipeline()
                with open(FEEDBACK_ANALYSIS_TIMESTAMP_FILE, "w") as f:
                    f.write(datetime.now().isoformat())
        except Exception as e:
            ITServiceHelper.log_action(
                "error", f"Error during feedback analysis scheduling: {e}\n{traceback.format_exc()}")
    app.run(debug=True, host='0.0.0.0', port=5000)
