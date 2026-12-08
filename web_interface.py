#!/usr/bin/env python3
"""
Al-Ghazali RAG - web chat interface.

    export FIREWORKS_API_KEY=...        # or LLM_PROVIDER=anthropic|openai|ollama
    python web_interface.py             # http://localhost:5000

Questions are answered by ``llm_integration.RAGPipeline``: hybrid retrieval
over the Arabic text, then a grounded answer that cites numbered passages.
"""

import os
import secrets
import threading
from datetime import datetime
from typing import Any, Dict

from flask import Flask, jsonify, render_template_string, request, session

from llm_integration import PROVIDERS, LLMConfig, LLMError, RAGPipeline

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(16)

_pipeline = None
_pipeline_lock = threading.Lock()


def get_pipeline() -> RAGPipeline:
    """Build the pipeline once (model loading is slow) and reuse it."""
    global _pipeline
    with _pipeline_lock:
        if _pipeline is None:
            _pipeline = RAGPipeline()
        return _pipeline


def api_key_configured() -> bool:
    try:
        cfg = LLMConfig()
    except ValueError:
        return False
    return PROVIDERS[cfg.provider]["key_env"] is None or bool(cfg.api_key)


def process_question(question: str) -> Dict[str, Any]:
    timestamp = datetime.now().strftime("%H:%M:%S")
    try:
        result = get_pipeline().answer(question)
    except (LLMError, ValueError, RuntimeError) as e:
        return {"success": False, "error": str(e), "question": question, "timestamp": timestamp}
    return {
        "success": True,
        "question": question,
        "answer": result["answer"],
        "sources": result["sources"],
        "provider": result["provider"],
        "timestamp": timestamp,
    }


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>الإمام الغزالي - نظام البحث الذكي | Al-Ghazali RAG System</title>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Amiri:wght@400;700&family=Noto+Sans+Arabic:wght@400;600;700&display=swap');
        
        :root {
            --primary-color: #3b82f6;
            --secondary-color: #f59e0b;
            --success-color: #10b981;
            --error-color: #ef4444;
            --background-color: #0f172a;
            --card-background: #1e293b;
            --text-color: #f1f5f9;
            --border-color: #334155;
            --shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
            --accent-color: #8b5cf6;
        }
        
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Noto Sans Arabic', 'Amiri', Arial, sans-serif;
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #334155 100%);
            min-height: 100vh;
            color: var(--text-color);
            direction: rtl;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            min-height: 100vh;
            display: flex;
            flex-direction: column;
        }
        
        .header {
            text-align: center;
            margin-bottom: 30px;
            color: white;
        }
        
        .header h1 {
            font-size: 2.5em;
            font-weight: 700;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        
        .header p {
            font-size: 1.2em;
            opacity: 0.9;
        }
        
        .chat-container {
            background: var(--card-background);
            border-radius: 20px;
            box-shadow: var(--shadow);
            flex: 1;
            display: flex;
            flex-direction: column;
            overflow: hidden;
            max-height: 70vh;
        }
        
        .chat-header {
            background: var(--primary-color);
            color: white;
            padding: 20px;
            text-align: center;
            font-weight: 600;
            font-size: 1.1em;
        }
        
        .chat-messages {
            flex: 1;
            overflow-y: auto;
            padding: 20px;
            background: var(--background-color);
        }
        
        .message {
            margin-bottom: 20px;
            animation: fadeIn 0.5s ease-in;
        }
        
        .user-message {
            text-align: left;
        }
        
        .user-message .content {
            background: var(--primary-color);
            color: white;
            padding: 15px 20px;
            border-radius: 20px 20px 5px 20px;
            display: inline-block;
            max-width: 80%;
            font-size: 1.1em;
        }
        
        .ai-message {
            text-align: right;
        }
        
        .ai-message .content {
            background: var(--card-background);
            color: var(--text-color);
            padding: 20px;
            border-radius: 20px 20px 20px 5px;
            display: inline-block;
            max-width: 90%;
            border: 2px solid var(--border-color);
            line-height: 1.6;
            font-size: 1.05em;
            box-shadow: var(--shadow);
        }
        
        .sources {
            margin-top: 15px;
            padding: 10px;
            background: rgba(139, 92, 246, 0.1);
            border-radius: 10px;
            border-right: 4px solid var(--accent-color);
        }
        
        .sources h4 {
            color: var(--accent-color);
            margin-bottom: 8px;
            font-size: 0.9em;
        }
        
        .sources ul {
            list-style: none;
            font-size: 0.85em;
            color: #94a3b8;
        }
        
        .sources li {
            margin-bottom: 5px;
        }
        
        .input-container {
            padding: 20px;
            background: var(--card-background);
            border-top: 1px solid var(--border-color);
        }
        
        .input-form {
            display: flex;
            gap: 15px;
            align-items: center;
        }
        
        .input-field {
            flex: 1;
            padding: 15px 20px;
            border: 2px solid var(--border-color);
            border-radius: 25px;
            font-size: 1.1em;
            font-family: inherit;
            direction: rtl;
            transition: border-color 0.3s ease;
            background: var(--background-color);
            color: var(--text-color);
        }
        
        .input-field:focus {
            outline: none;
            border-color: var(--primary-color);
            box-shadow: 0 0 0 3px rgba(30, 64, 175, 0.1);
        }
        
        .send-button {
            padding: 15px 25px;
            background: var(--primary-color);
            color: white;
            border: none;
            border-radius: 25px;
            font-size: 1.1em;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
            min-width: 100px;
        }
        
        .send-button:hover {
            background: var(--accent-color);
            transform: translateY(-2px);
            box-shadow: 0 8px 15px rgba(139, 92, 246, 0.3);
        }
        
        .send-button:disabled {
            background: #9ca3af;
            cursor: not-allowed;
            transform: none;
        }
        
        .loading {
            text-align: center;
            padding: 20px;
            color: var(--primary-color);
            font-weight: 600;
        }
        
        .error {
            background: #fef2f2;
            color: var(--error-color);
            padding: 15px;
            border-radius: 10px;
            border-right: 4px solid var(--error-color);
            margin: 10px 0;
        }
        
        .status {
            text-align: center;
            padding: 10px;
            margin-bottom: 20px;
            border-radius: 10px;
            font-weight: 600;
        }
        
        .status.success {
            background: #d1fae5;
            color: var(--success-color);
            border: 1px solid #a7f3d0;
        }
        
        .status.error {
            background: #fef2f2;
            color: var(--error-color);
            border: 1px solid #fecaca;
        }
        
        .example-questions {
            background: white;
            border-radius: 15px;
            padding: 20px;
            margin-top: 20px;
            box-shadow: var(--shadow);
        }
        
        .example-questions h3 {
            color: var(--primary-color);
            margin-bottom: 15px;
            text-align: center;
        }
        
        .example-buttons {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 10px;
        }
        
        .example-button {
            background: #f3f4f6;
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 12px 15px;
            cursor: pointer;
            transition: all 0.3s ease;
            font-size: 0.95em;
            text-align: right;
        }
        
        .example-button:hover {
            background: var(--primary-color);
            color: white;
            transform: translateY(-2px);
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        @media (max-width: 768px) {
            .container {
                padding: 10px;
            }
            
            .header h1 {
                font-size: 2em;
            }
            
            .input-form {
                flex-direction: column;
                gap: 10px;
            }
            
            .send-button {
                width: 100%;
            }
            
            .example-buttons {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🕌 الإمام الغزالي - نظام البحث الذكي</h1>
            <p>اسأل عن كتاب "المنقذ من الضلال" | Ask about "The Deliverer from Error"</p>
        </div>
        
        <div id="status" class="status" style="display: none;"></div>
        
        <div class="chat-container">
            <div class="chat-header">
                💬 محادثة مع الذكاء الاصطناعي حول كتاب المنقذ من الضلال
            </div>
            
            <div class="chat-messages" id="chatMessages">
                <div class="message ai-message">
                    <div class="content">
                        مرحباً بك! أنا مساعد ذكي متخصص في كتاب "المنقذ من الضلال" للإمام أبي حامد الغزالي.
                        يمكنك أن تسألني أي سؤال عن الكتاب باللغة العربية أو الإنجليزية، وسأجيبك بناءً على النص الأصلي مع ذكر المصادر.
                        <br><br>
                        Welcome! I'm an AI assistant specialized in Al-Ghazali's "The Deliverer from Error". 
                        You can ask me any question about the book in Arabic or English, and I'll answer based on the original text with source citations.
                    </div>
                </div>
            </div>
            
            <div class="input-container">
                <form class="input-form" onsubmit="sendMessage(event)">
                    <input 
                        type="text" 
                        id="questionInput" 
                        class="input-field" 
                        placeholder="اكتب سؤالك هنا... | Write your question here..."
                        required
                    >
                    <button type="submit" id="sendButton" class="send-button">
                        إرسال | Send
                    </button>
                </form>
            </div>
        </div>
        
        <div class="example-questions">
            <h3>أسئلة مقترحة | Sample Questions</h3>
            <div class="example-buttons">
                <div class="example-button" onclick="askExample('ما هو موقف الغزالي من الصوفية؟')">
                    ما هو موقف الغزالي من الصوفية؟
                </div>
                <div class="example-button" onclick="askExample('لماذا ترك الغزالي التدريس في بغداد؟')">
                    لماذا ترك الغزالي التدريس في بغداد؟
                </div>
                <div class="example-button" onclick="askExample('What is Al-Ghazali\\'s opinion on philosophy?')">
                    What is Al-Ghazali's opinion on philosophy?
                </div>
                <div class="example-button" onclick="askExample('كيف وصف الغزالي تجربته مع الشك؟')">
                    كيف وصف الغزالي تجربته مع الشك؟
                </div>
            </div>
        </div>
    </div>

    <script>
        let isLoading = false;
        
        async function sendMessage(event) {
            event.preventDefault();
            
            if (isLoading) return;
            
            const input = document.getElementById('questionInput');
            const question = input.value.trim();
            
            if (!question) return;
            
            // Add user message to chat
            addMessage(question, 'user');
            
            // Clear input and disable button
            input.value = '';
            setLoading(true);
            
            try {
                const response = await fetch('/ask', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({ question: question })
                });
                
                const data = await response.json();
                
                if (data.success) {
                    addMessage(data.answer, 'ai', data.sources, data.provider);
                } else {
                    addMessage(`خطأ: ${data.error}`, 'error');
                }
            } catch (error) {
                addMessage(`خطأ في الاتصال: ${error.message}`, 'error');
            } finally {
                setLoading(false);
            }
        }
        
        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text == null ? '' : String(text);
            return div.innerHTML;
        }

        function addMessage(content, type, sources = null, provider = null) {
            const messagesContainer = document.getElementById('chatMessages');
            const messageDiv = document.createElement('div');
            messageDiv.className = `message ${type}-message`;
            
            let sourcesHtml = '';
            if (sources && sources.length > 0) {
                sourcesHtml = `
                    <div class="sources">
                        <h4>📚 المصادر | Sources:</h4>
                        <ul>
                            ${sources.map((source, index) => `<li>[${index + 1}] ${escapeHtml(source)}</li>`).join('')}
                        </ul>
                    </div>
                `;
            }
            
            let providerInfo = '';
            if (provider) {
                providerInfo = `<div style="font-size: 0.8em; color: #6b7280; margin-top: 10px;">⚙️ ${escapeHtml(provider)}</div>`;
            }
            
            messageDiv.innerHTML = `
                <div class="content">
                    <div style="white-space: pre-wrap;">${escapeHtml(content)}</div>
                    ${sourcesHtml}
                    ${providerInfo}
                </div>
            `;
            
            messagesContainer.appendChild(messageDiv);
            messagesContainer.scrollTop = messagesContainer.scrollHeight;
        }
        
        function setLoading(loading) {
            isLoading = loading;
            const button = document.getElementById('sendButton');
            const input = document.getElementById('questionInput');
            
            if (loading) {
                button.disabled = true;
                button.textContent = 'جاري التفكير... | Thinking...';
                input.disabled = true;
                
                // Add loading message
                addMessage('🤔 جاري البحث في النصوص والتفكير في الإجابة...', 'loading');
            } else {
                button.disabled = false;
                button.textContent = 'إرسال | Send';
                input.disabled = false;
                input.focus();
                
                // Remove loading message
                const loadingMessages = document.querySelectorAll('.loading-message');
                loadingMessages.forEach(msg => msg.remove());
            }
        }
        
        function askExample(question) {
            document.getElementById('questionInput').value = question;
            document.getElementById('questionInput').focus();
        }
        
        // Check system status on load
        async function checkStatus() {
            try {
                const response = await fetch('/status');
                const data = await response.json();
                
                const statusDiv = document.getElementById('status');
                
                if (data.api_key_configured) {
                    statusDiv.className = 'status success';
                    statusDiv.textContent = '✅ النظام جاهز للاستخدام | System Ready';
                    statusDiv.style.display = 'block';
                    setTimeout(() => {
                        statusDiv.style.display = 'none';
                    }, 3000);
                } else {
                    statusDiv.className = 'status error';
                    statusDiv.textContent = '⚠️ مفتاح API غير مُعيّن | API Key not configured';
                    statusDiv.style.display = 'block';
                }
            } catch (error) {
                console.error('Status check failed:', error);
            }
        }
        
        // Initialize
        window.onload = function() {
            checkStatus();
            document.getElementById('questionInput').focus();
        };
        
        // Enter key support
        document.getElementById('questionInput').addEventListener('keypress', function(e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendMessage(e);
            }
        });
    </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/ask", methods=["POST"])
def ask_question():
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()
    if not question:
        return jsonify({"success": False, "error": "السؤال فارغ | Question is empty"})
    if len(question) > 1000:
        return jsonify({"success": False, "error": "السؤال طويل جداً | Question is too long"})
    if not api_key_configured():
        return jsonify({"success": False, "error": "API key for the selected LLM provider is not set."})

    result = process_question(question)
    # keep a short history only: Flask sessions live in a ~4 KB cookie
    history = session.get("conversation", [])[-4:]
    history.append({k: result.get(k) for k in ("question", "timestamp", "success")})
    session["conversation"] = history
    return jsonify(result)


@app.route("/history")
def get_history():
    return jsonify(session.get("conversation", []))


@app.route("/clear")
def clear_history():
    session["conversation"] = []
    return jsonify({"success": True})


@app.route("/status")
def system_status():
    return jsonify({"api_key_configured": api_key_configured(), "rag_system_ready": _pipeline is not None})


if __name__ == "__main__":
    if not api_key_configured():
        print("⚠️  No API key for the selected LLM provider (LLM_PROVIDER, default: fireworks).")
    print("🚀 Loading models and index ...")
    try:
        get_pipeline()
    except LLMError as e:
        print(f"⚠️  {e} - the server will start, but questions will fail until it is set.")
    port = int(os.getenv("PORT", "5000"))
    print(f"🌐 http://localhost:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
