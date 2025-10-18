# models.py
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, Index, ForeignKey, Float
from sqlalchemy.orm import declarative_base
from werkzeug.security import generate_password_hash, check_password_hash # Import password hashing
from datetime import datetime
import os
from dotenv import load_dotenv



load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///it_helpdesk.db")
Base = declarative_base()

# The Ticket model is being phased out as ticket data will now reside in Freshservice.
# If you need to store a local reference or cache, you might redefine a simpler model,
# but for now, we assume Freshservice is the sole source of truth for ticket details.
# class Ticket(Base):
#     __tablename__ = 'ticket'
#     id = Column(Integer, primary_key=True)
#     ticket_id = Column(String(20), unique=True, nullable=False) # This would be Freshservice ID if stored locally
#     issue_type = Column(String(100), nullable=False)
#     description = Column(Text, nullable=False)
#     session_id = Column(String(50), nullable=False) # Still relevant for linking chat session to an external ticket
#     timestamp = Column(DateTime, default=datetime.utcnow)
#     status = Column(String(50), nullable=False, default='Open') # Freshservice status
#     assigned_team = Column(String(100), nullable=True) # Team name

#     def __repr__(self):
#         return f"<Ticket {self.ticket_id} | Status: {self.status}>"

class ChatLog(Base):
    __tablename__ = 'chat_log'
    id = Column(Integer, primary_key=True)
    session_id = Column(String(50), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey('user.id'), nullable=True, index=True)
    message_type = Column(String(20), nullable=False)
    content = Column(Text, nullable=False)
    tool_calls = Column(Text, nullable=True)
    tool_call_id = Column(String(50), nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    __table_args__ = (Index('ix_chat_log_session_id', 'session_id'), )

    def __repr__(self):
        return f"<ChatLog {self.id} | Session: {self.session_id} | Type: {self.message_type}>"

# --- Add User Model ---
class User(Base):
    __tablename__ = 'user'
    id = Column(Integer, primary_key=True)
    username = Column(String(80), unique=True, nullable=False)
    password_hash = Column(String(256), nullable=False) # Increased length for hash
    full_name = Column(String(120), nullable=True)
    department = Column(String(120), nullable=True)
    role = Column(String(50), nullable=False, default='user') # e.g., 'admin', 'agent', 'user'
    chat_session_id = Column(String, unique=True, nullable=True)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    def __repr__(self):
        return f'<User {self.username} | Role: {self.role}>'

class FeedbackLog(Base):
    __tablename__ = 'feedback_log'
    id = Column(Integer, primary_key=True)
    session_id = Column(String(50), nullable=False, index=True)
    # Link to the specific AI message in ChatLog this feedback is for
    chat_log_id = Column(Integer, ForeignKey('chat_log.id'), nullable=True)
    user_id = Column(Integer, ForeignKey('user.id'), nullable=True) # If feedback is from an authenticated user
    feedback_type = Column(String(50), nullable=False)  # e.g., 'thumb_up', 'thumb_down', 'rating_positive', 'rating_negative', 'incorrect_escalation'
    rating_value = Column(Integer, nullable=True) # e.g., 1-5 stars
    comment = Column(Text, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow) # Added timestamp
    rag_document_ids = Column(Text, nullable=True) # Store as JSON string

    def __repr__(self):
        return f"<FeedbackLog {self.id} | Session: {self.session_id} | Type: {self.feedback_type}>"

class DocumentRating(Base):
    __tablename__ = 'document_rating'
    # This ID should match the IDs used in your ChromaDB vector store for RAG documents/chunks
    document_id = Column(String(512), primary_key=True) # Increased length for potentially long IDs
    positive_feedback_count = Column(Integer, default=0)
    negative_feedback_count = Column(Integer, default=0)
    # Wilson score interval lower bound for a more robust score, or simpler (pos - neg) / total
    # For simplicity, let's use a basic score for now.
    # More advanced: last_updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    current_score = Column(Float, default=0.0, index=True) # Ensure Float is imported from sqlalchemy

    def __repr__(self):
        return f"<DocumentRating {self.document_id} | Score: {self.current_score}>"


# Optional: Function to get engine/session if needed outside Flask context
def get_db_engine():
    return create_engine(DATABASE_URL)
