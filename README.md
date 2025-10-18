# AI Service Desk Agent

An intelligent IT service desk assistant powered by LangChain, LangGraph, and advanced AI models. This system provides automated ticket routing, intelligent conversation handling, and comprehensive knowledge management for IT support operations.

## 🚀 Features

### Core Capabilities
- **Intelligent Conversation Routing**: Multi-agent system with specialized agents for different types of requests
- **Voice Integration**: Speech-to-text and text-to-speech capabilities for hands-free interaction
- **RAG-Powered Knowledge Base**: Retrieval-Augmented Generation using ChromaDB for contextual responses
- **Automated Ticket Management**: Integration with Freshservice for ticket creation and management
- **Multi-Model Support**: OpenAI GPT and Groq models for different complexity levels
- **Real-time Feedback System**: User feedback collection and document rating system

### Agent Architecture
- **Planner Agent**: Routes conversations to appropriate specialized agents
- **Transaction Agent**: Handles standard IT support requests and tool usage
- **Escalation Agent**: Manages urgent issues and high-priority escalations
- **Greeting Agent**: Handles initial user interactions
- **Fallback Agent**: Manages unclear or off-topic requests

### Advanced Features
- **Team-based Routing**: Intelligent ticket routing based on keyword analysis
- **Knowledge Base Integration**: Support for PDF, Excel, text, and web content
- **Session Management**: Persistent conversation history and context
- **Feedback Analytics**: Document rating and feedback analysis system
- **Docker Support**: Containerized deployment ready

## 🏗️ Architecture

### System Components

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Frontend      │    │   Flask API     │    │   AI Agents     │
│   (HTML/JS)     │◄──►│   (REST API)    │◄──►│   (LangGraph)   │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                              │
                              ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   ChromaDB      │    │   SQLAlchemy    │    │   Freshservice   │
│   (Vector DB)   │    │   (PostgreSQL)  │    │   (Ticketing)    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

### Technology Stack
- **Backend**: Flask, SQLAlchemy, LangChain, LangGraph
- **AI Models**: OpenAI GPT-4, Groq (Llama models)
- **Vector Database**: ChromaDB with SentenceTransformers
- **Database**: PostgreSQL/SQLite
- **Frontend**: HTML5, Tailwind CSS, JavaScript
- **Voice**: SpeechRecognition, gTTS, PyDub
- **Document Processing**: PyPDF2, pandas, BeautifulSoup

## 📋 Prerequisites

- Python 3.11+
- PostgreSQL (optional, SQLite supported)
- Required API Keys:
  - OpenAI API Key
  - Groq API Key
  - Freshservice API credentials

## 🛠️ Installation

### 1. Clone the Repository
```bash
git clone <repository-url>
cd AI-Service-Desk-Agent
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Environment Configuration
Create a `.env` file in the project root:

```env
# Database Configuration
DATABASE_URL=postgresql://username:password@localhost:5432/ai_service_desk
# or for SQLite: DATABASE_URL=sqlite:///it_helpdesk.db

# API Keys
OPENAI_API_KEY=your_openai_api_key
GROQ_API_KEY=your_groq_api_key
OPENAI_MODEL=gpt-4o

# Freshservice Configuration
FRESHSERVICE_API_KEY=your_freshservice_api_key
FRESHSERVICE_DOMAIN=your_domain.freshservice.com

# Application Configuration
SECRET_KEY=your_secret_key_here
FLASK_ENV=development

# Admin User Configuration
ADMIN_USERNAME=admin
ADMIN_PASSWORD=secure_password
ADMIN_FULL_NAME=Admin User
ADMIN_DEPARTMENT=IT
ADMIN_ROLE=admin
```

### 4. Database Setup
```bash
# Create database tables
python -c "from app import app, db; app.app_context().push(); db.create_all()"

# Create initial admin user
python create_user.py
```

### 5. Initialize Knowledge Base
```bash
# Populate vector store with knowledge base documents
python populate_vector_store.py
```

## 🚀 Running the Application

### Development Mode
```bash
python app.py
```

### Production Mode with Docker
```bash
# Build Docker image
docker build -t ai-service-desk .

# Run container
docker run -p 5000:5000 --env-file .env ai-service-desk
```

## 📁 Project Structure

```
AI-Service-Desk-Agent/
├── agents/                          # AI Agent implementations
│   ├── planner_agent.py            # Conversation routing logic
│   ├── escalation_agent.py          # High-priority issue handling
│   └── transaction_agent.py         # Standard support requests
├── chroma_db_rag/                   # Vector database storage
├── knowledge_base_docs/              # Knowledge base documents
├── logs/                            # Application logs
├── static/                          # Frontend assets
│   ├── css/
│   ├── js/
│   └── logo.svg
├── templates/                       # HTML templates
│   ├── index.html                   # Main chat interface
│   ├── login.html                   # Authentication page
│   └── create_ticket.html           # Ticket creation form
├── temp_audio/                      # Temporary audio files
├── utils/                           # Utility functions
├── workflow/                        # LangGraph workflow definitions
├── app.py                          # Main Flask application
├── models.py                       # Database models
├── populate_vector_store.py        # RAG initialization script
├── create_user.py                  # User management script
├── requirements.txt                # Python dependencies
├── Dockerfile                      # Container configuration
└── team_keyword_config.json        # Team routing configuration
```

## 🔧 Configuration

### Team Routing Configuration
The system uses `team_keyword_config.json` to map keywords to specific support teams:

```json
{
  "IT Control": {
    "keywords": ["password reset", "account lockout", "access issues"],
    "group_id": 8000343702
  },
  "Asset Management": {
    "keywords": ["laptop request", "hardware", "printer issue"],
    "group_id": 8000344089
  }
}
```

### Knowledge Base Management
- Place documents in `knowledge_base_docs/` directory
- Supported formats: PDF, Excel, text, markdown, JSON
- Run `python populate_vector_store.py` to update the knowledge base

## 📊 API Endpoints

### Chat Endpoints
- `POST /api/chat` - Send message to AI assistant
- `POST /api/voice_chat` - Voice-based chat interaction
- `GET /api/wizzy_queries` - Retrieve conversation history

### Ticket Management
- `GET /api/tickets` - List tickets
- `GET /api/tickets/<ticket_id>` - Get ticket details
- `GET /api/tickets/by-session/<session_id>` - Get tickets by session

### Feedback System
- `POST /api/feedback` - Submit feedback on AI responses

### Authentication
- `POST /api/login` - User authentication
- `POST /api/logout` - User logout

## 🔍 Usage Examples

### Basic Chat Interaction
```javascript
// Send a message to the AI assistant
fetch('/api/chat', {
    method: 'POST',
    headers: {
        'Content-Type': 'application/json',
    },
    body: JSON.stringify({
        message: "My laptop is running very slow",
        session_id: "unique-session-id"
    })
})
.then(response => response.json())
.then(data => console.log(data));
```

### Voice Chat
```javascript
// Send audio file for voice processing
const formData = new FormData();
formData.append('audio', audioFile);
formData.append('session_id', sessionId);

fetch('/api/voice_chat', {
    method: 'POST',
    body: formData
})
.then(response => response.json())
.then(data => console.log(data));
```

## 🧪 Testing

### Manual Testing
1. Start the application: `python app.py`
2. Navigate to `http://localhost:5000`
3. Test chat functionality with various IT support scenarios
4. Test voice features using microphone input
5. Verify ticket creation and routing

### Automated Testing
```bash
# Run unit tests (if available)
python -m pytest tests/

# Test API endpoints
curl -X POST http://localhost:5000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "test message", "session_id": "test-session"}'
```

## 📈 Monitoring and Logs

### Log Files
- `logs/` directory contains application logs
- `chat_audit_log.txt` - Conversation audit trail
- `login_log.txt` - Authentication logs
- `escalations.txt` - Escalation tracking

### Performance Monitoring
- Monitor ChromaDB collection size
- Track API response times
- Monitor database query performance
- Review feedback analytics

## 🔒 Security Considerations

### Authentication
- Session-based authentication for admin functions
- Secure password hashing using Werkzeug
- CORS configuration for cross-origin requests

### Data Protection
- Environment variables for sensitive configuration
- Secure API key management
- Database connection security

### Best Practices
- Regular security updates
- API rate limiting (recommended)
- Input validation and sanitization
- Secure file upload handling

## 🚀 Deployment

### Production Checklist
- [ ] Configure production database
- [ ] Set up proper environment variables
- [ ] Configure reverse proxy (nginx)
- [ ] Set up SSL certificates
- [ ] Configure monitoring and logging
- [ ] Set up backup procedures
- [ ] Test all integrations

### Docker Deployment
```bash
# Build production image
docker build -t ai-service-desk:latest .

# Run with environment file
docker run -d \
  --name ai-service-desk \
  --env-file .env \
  -p 5000:5000 \
  ai-service-desk:latest
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

For technical support or questions:
- Check the logs in the `logs/` directory
- Review the configuration files
- Ensure all API keys are properly configured
- Verify database connectivity

## 🔄 Updates and Maintenance

### Regular Maintenance Tasks
1. Update knowledge base documents
2. Review and update team routing configuration
3. Monitor and analyze feedback data
4. Update AI model configurations
5. Backup database and vector store

### Performance Optimization
- Monitor ChromaDB collection size
- Optimize database queries
- Review and update embedding models
- Analyze conversation patterns for improvements

---

**Note**: This system is designed for enterprise IT service desk operations. Ensure proper security measures and access controls are in place before deploying to production environments.
