# agents/planner_agent.py
import os
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI # Import ChatOpenAI
from langchain_core.runnables import Runnable
from dotenv import load_dotenv
load_dotenv()

# --- MODIFIED PROMPT ---
prompt = PromptTemplate.from_template(
   """
    You are a decision-making agent for an IT service desk assistant.
    Your goal is to classify the user's *latest* message based on the conversation context.

    **Conversation Context:**
    Previous AI Message: {previous_ai_message}
    User's Latest Message: {input}

    **Your Task:**
    Analyze the "User's Latest Message". Considering the "Previous AI Message" for context (especially if it ended in a question), decide the primary intent or type of the user's latest message.

    **Decision Rules:**
    - "transaction": Choose this if the user is asking a standard IT support question, requesting an action (like password reset, software install, ticket creation), asking for status, asking the assistant to use one of its tools (like querying the database or opening a website), OR if the user is simply confirming/denying a question asked in the "Previous AI Message" (e.g., responding "yes", "no", "okay", "do it", "sure", "confirm" to a question like "Would you like me to...?").
      Examples of IT support questions include: "printer not working", "login issue", "application error", "what is SEABaaS?", "how do I reset my password?", "my laptop is slow". The transaction agent will handle out-of-scope questions; your job is to route any potential support query to it.
    - "escalation": Choose this if the user's message indicates urgency, high frustration, mentions critical hardware failure (broken screen, won't turn on), or repeated unresolved issues *after* troubleshooting has been attempted. Do NOT choose this for simple confirmations to escalate.
    - "greeting": Choose this only if the user's message is purely a greeting (e.g., 'hello', 'hi').
    - "closing": Choose this if the user's message indicates the conversation is ending or they have no further requests (e.g., 'thanks', 'bye', 'nothing else', 'no more questions', 'that's all').
    - "fallback": Choose this if the user's message is unclear, off-topic, or cannot be understood in the context of the conversation (e.g., random words, unrelated questions).

    **Model Suggestion (for 'transaction' only):**
    - If the 'transaction' seems complex (e.g., requires detailed troubleshooting, involves core banking issues, needs careful interpretation of history or tool use), suggest 'openai'.
    - If the 'transaction' seems simple (e.g., basic status check, straightforward confirmation, simple tool use like opening a website, common card issues), suggest 'groq'.
    - For 'greeting', 'escalation', 'fallback', 'closing', suggest 'default'.

    **Output Format:**
    Respond with the decision word, followed by a comma, followed by the suggested model key ('openai', 'groq', or 'default').
    Valid decisions: "transaction", "escalation", "greeting", "fallback", "closing".
    Example 1 (Complex Transaction): transaction,openai
    Example 2 (Simple Greeting): greeting,default
    Example 3 (Closing): closing,default

    Decision:
    """
)
# --- END MODIFIED PROMPT ---


def get_planner_agent() -> Runnable:
    """Returns the LLM runnable configured for planning."""
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set for planner.")
    openai_model = os.getenv("OPENAI_MODEL", "gpt-4o") # Use a faster model for planner if desired
    llm = ChatOpenAI(openai_api_key=openai_api_key, model=openai_model)
    return llm
