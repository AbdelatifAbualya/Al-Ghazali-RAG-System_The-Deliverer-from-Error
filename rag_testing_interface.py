#!/usr/bin/env python3
"""
Al-Ghazali RAG - retrieval testing interface (no LLM, no API key needed).

    python rag_testing_interface.py     # http://localhost:5001

Shows, for any question, the passages the hybrid retriever returns together
with their semantic similarity, BM25 score and fused (RRF) score.
"""

import os
import threading
from datetime import datetime
from typing import Any, Dict

from flask import Flask, jsonify, render_template_string, request

from al_ghazali_rag import AlGhazaliRAG

app = Flask(__name__)

rag_system = None
_lock = threading.Lock()


def initialize_rag_system() -> bool:
    global rag_system
    with _lock:
        if rag_system is None:
            rag = AlGhazaliRAG()
            rag.setup()
            rag_system = rag
    return True


def get_relevance_level(hit: Dict[str, Any]) -> Dict[str, str]:
    """
    Coarse relevance label. Embedding models squeeze cosine similarities into
    a narrow band, so raw similarity thresholds are misleading. A passage that
    both the semantic and the keyword retriever found is the strongest signal.
    """
    both = hit["bm25_score"] > 0 and hit["dense_similarity"] is not None
    if both and hit["rank"] <= 2:
        return {"level": "عالي جداً | Very High", "color": "#059669", "description": "وجده البحث الدلالي والبحث بالكلمات معاً"}
    if both:
        return {"level": "عالي | High", "color": "#0891b2", "description": "وجده البحث الدلالي والبحث بالكلمات"}
    if hit["rank"] <= 3:
        return {"level": "متوسط | Medium", "color": "#ea580c", "description": "وجده أحد أسلوبي البحث فقط"}
    return {"level": "منخفض | Low", "color": "#dc2626", "description": "صلة ضعيفة محتملة"}


def test_retrieval(query: str, n_results: int = 5) -> Dict[str, Any]:
    initialize_rag_system()
    hits = rag_system.retrieve(query, n_results)
    chunks = []
    for h in hits:
        sim = h["dense_similarity"] if h["dense_similarity"] is not None else 0.0
        chunks.append(
            {
                "rank": h["rank"],
                "similarity_score": sim,
                "distance": 1 - sim,
                "bm25_score": h["bm25_score"],
                "fused_score": h["fused_score"],
                "rerank_score": h["rerank_score"],
                "relevance_level": get_relevance_level(h),
                "content": h["text"],
                "content_preview": h["text"][:200] + ("..." if len(h["text"]) > 200 else ""),
                "word_count": len(h["text"].split()),
                "char_count": len(h["text"]),
                "metadata": h["metadata"],
            }
        )
    return {
        "success": True,
        "query": query,
        "total_chunks": len(rag_system.chunks),
        "retrieved_count": len(chunks),
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "chunks": chunks,
    }


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>اختبار استرجاع النصوص - الغزالي | RAG Retrieval Testing</title>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Amiri:wght@400;700&family=Noto+Sans+Arabic:wght@400;600;700&display=swap');
        
        :root {
            --primary-color: #7c3aed;
            --secondary-color: #f59e0b;
            --success-color: #059669;
            --warning-color: #ea580c;
            --error-color: #dc2626;
            --background-color: #f8fafc;
            --card-background: #ffffff;
            --text-color: #1f2937;
            --border-color: #e5e7eb;
            --shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        }
        
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Noto Sans Arabic', 'Amiri', Arial, sans-serif;
            background: linear-gradient(135deg, #8b5cf6 0%, #ec4899 100%);
            min-height: 100vh;
            color: var(--text-color);
            direction: rtl;
        }
        
        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
            min-height: 100vh;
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
        
        .testing-panel {
            background: var(--card-background);
            border-radius: 20px;
            box-shadow: var(--shadow);
            padding: 30px;
            margin-bottom: 30px;
        }
        
        .testing-form {
            display: grid;
            grid-template-columns: 1fr auto auto;
            gap: 15px;
            align-items: end;
            margin-bottom: 20px;
        }
        
        .form-group {
            display: flex;
            flex-direction: column;
        }
        
        .form-group label {
            font-weight: 600;
            margin-bottom: 8px;
            color: var(--primary-color);
        }
        
        .form-group input, .form-group select {
            padding: 12px 15px;
            border: 2px solid var(--border-color);
            border-radius: 10px;
            font-size: 1em;
            font-family: inherit;
            direction: rtl;
        }
        
        .form-group input:focus, .form-group select:focus {
            outline: none;
            border-color: var(--primary-color);
            box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.1);
        }
        
        .test-button {
            padding: 12px 25px;
            background: var(--primary-color);
            color: white;
            border: none;
            border-radius: 10px;
            font-size: 1em;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
            height: fit-content;
        }
        
        .test-button:hover {
            background: #6d28d9;
            transform: translateY(-2px);
        }
        
        .test-button:disabled {
            background: #9ca3af;
            cursor: not-allowed;
            transform: none;
        }
        
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-bottom: 20px;
        }
        
        .stat-card {
            background: #f8fafc;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
            border: 2px solid var(--border-color);
        }
        
        .stat-value {
            font-size: 2em;
            font-weight: 700;
            color: var(--primary-color);
        }
        
        .stat-label {
            font-size: 0.9em;
            color: #6b7280;
            margin-top: 5px;
        }
        
        .results-container {
            background: var(--card-background);
            border-radius: 20px;
            box-shadow: var(--shadow);
            overflow: hidden;
        }
        
        .results-header {
            background: var(--primary-color);
            color: white;
            padding: 20px;
            text-align: center;
            font-weight: 600;
            font-size: 1.2em;
        }
        
        .chunk-result {
            border-bottom: 1px solid var(--border-color);
            padding: 25px;
            transition: background-color 0.3s ease;
        }
        
        .chunk-result:hover {
            background: #f9fafb;
        }
        
        .chunk-result:last-child {
            border-bottom: none;
        }
        
        .chunk-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 15px;
            flex-wrap: wrap;
            gap: 10px;
        }
        
        .rank-badge {
            background: var(--primary-color);
            color: white;
            padding: 8px 15px;
            border-radius: 20px;
            font-weight: 600;
            font-size: 0.9em;
        }
        
        .relevance-badge {
            padding: 6px 12px;
            border-radius: 15px;
            font-size: 0.85em;
            font-weight: 600;
            color: white;
        }
        
        .similarity-score {
            font-size: 1.1em;
            font-weight: 600;
            color: var(--primary-color);
        }
        
        .chunk-metadata {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 10px;
            margin-bottom: 15px;
            padding: 15px;
            background: #f3f4f6;
            border-radius: 10px;
            font-size: 0.9em;
        }
        
        .metadata-item {
            display: flex;
            justify-content: space-between;
        }
        
        .metadata-label {
            font-weight: 600;
            color: #6b7280;
        }
        
        .chunk-content {
            background: white;
            padding: 20px;
            border-radius: 10px;
            border: 1px solid var(--border-color);
            line-height: 1.8;
            font-size: 1.05em;
        }
        
        .content-preview {
            color: #6b7280;
            font-style: italic;
            margin-bottom: 10px;
        }
        
        .expand-button {
            background: none;
            border: 1px solid var(--primary-color);
            color: var(--primary-color);
            padding: 5px 15px;
            border-radius: 5px;
            cursor: pointer;
            font-size: 0.9em;
            margin-top: 10px;
        }
        
        .expand-button:hover {
            background: var(--primary-color);
            color: white;
        }
        
        .no-results {
            text-align: center;
            padding: 40px;
            color: #6b7280;
            font-size: 1.2em;
        }
        
        .loading {
            text-align: center;
            padding: 40px;
            color: var(--primary-color);
            font-size: 1.2em;
        }
        
        .error {
            background: #fef2f2;
            border: 1px solid #fecaca;
            color: var(--error-color);
            padding: 20px;
            border-radius: 10px;
            margin: 20px 0;
        }
        
        .example-queries {
            margin-top: 20px;
        }
        
        .example-queries h3 {
            color: var(--primary-color);
            margin-bottom: 15px;
        }
        
        .example-buttons {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 10px;
        }
        
        .example-button {
            background: #f3f4f6;
            border: 1px solid var(--border-color);
            border-radius: 8px;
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
        
        @media (max-width: 768px) {
            .testing-form {
                grid-template-columns: 1fr;
            }
            
            .chunk-header {
                flex-direction: column;
                align-items: flex-start;
            }
            
            .stats-grid {
                grid-template-columns: repeat(2, 1fr);
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🔍 اختبار استرجاع النصوص</h1>
            <p>تحليل جودة البحث في كتاب "المنقذ من الضلال" | RAG Retrieval Quality Testing</p>
        </div>
        
        <div class="testing-panel">
            <h2 style="color: var(--primary-color); margin-bottom: 20px; text-align: center;">
                🧪 لوحة اختبار الاسترجاع
            </h2>
            
            <form class="testing-form" onsubmit="testRetrieval(event)">
                <div class="form-group">
                    <label for="queryInput">الاستعلام | Query:</label>
                    <input 
                        type="text" 
                        id="queryInput" 
                        placeholder="اكتب استعلامك هنا..."
                        required
                    >
                </div>
                
                <div class="form-group">
                    <label for="numResults">عدد النتائج | Results:</label>
                    <select id="numResults">
                        <option value="3">3</option>
                        <option value="5" selected>5</option>
                        <option value="7">7</option>
                        <option value="10">10</option>
                    </select>
                </div>
                
                <button type="submit" id="testButton" class="test-button">
                    🔍 اختبر | Test
                </button>
            </form>
            
            <div class="example-queries">
                <h3>استعلامات مقترحة | Sample Queries:</h3>
                <div class="example-buttons">
                    <div class="example-button" onclick="setQuery('الصوفية')">الصوفية</div>
                    <div class="example-button" onclick="setQuery('الفلسفة')">الفلسفة</div>
                    <div class="example-button" onclick="setQuery('الشك')">الشك</div>
                    <div class="example-button" onclick="setQuery('التدريس في بغداد')">التدريس في بغداد</div>
                    <div class="example-button" onclick="setQuery('علم الكلام')">علم الكلام</div>
                    <div class="example-button" onclick="setQuery('النبوة')">النبوة</div>
                </div>
            </div>
        </div>
        
        <div id="statsContainer" style="display: none;">
            <div class="testing-panel">
                <div class="stats-grid" id="statsGrid">
                    <!-- Stats will be populated here -->
                </div>
            </div>
        </div>
        
        <div class="results-container" id="resultsContainer" style="display: none;">
            <div class="results-header">
                📊 نتائج الاسترجاع | Retrieval Results
            </div>
            <div id="resultsContent">
                <!-- Results will be populated here -->
            </div>
        </div>
    </div>

    <script>
        let isLoading = false;
        
        async function testRetrieval(event) {
            event.preventDefault();
            
            if (isLoading) return;
            
            const query = document.getElementById('queryInput').value.trim();
            const numResults = document.getElementById('numResults').value;
            
            if (!query) return;
            
            setLoading(true);
            showResults('جاري البحث في النصوص...', 'loading');
            
            try {
                const response = await fetch('/test_retrieval', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({ 
                        query: query,
                        n_results: parseInt(numResults)
                    })
                });
                
                const data = await response.json();
                
                if (data.success) {
                    displayResults(data);
                    displayStats(data);
                } else {
                    showResults(`خطأ: ${data.error}`, 'error');
                }
            } catch (error) {
                showResults(`خطأ في الاتصال: ${error.message}`, 'error');
            } finally {
                setLoading(false);
            }
        }
        
        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text == null ? '' : String(text);
            return div.innerHTML;
        }

        function displayStats(data) {
            const statsGrid = document.getElementById('statsGrid');
            const statsContainer = document.getElementById('statsContainer');
            
            statsGrid.innerHTML = `
                <div class="stat-card">
                    <div class="stat-value">${data.retrieved_count}</div>
                    <div class="stat-label">مقاطع مسترجعة</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">${data.total_chunks}</div>
                    <div class="stat-label">إجمالي المقاطع</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">${data.chunks[0] ? (data.chunks[0].similarity_score * 100).toFixed(1) + '%' : 'N/A'}</div>
                    <div class="stat-label">أفضل تطابق</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">${data.timestamp}</div>
                    <div class="stat-label">وقت البحث</div>
                </div>
            `;
            
            statsContainer.style.display = 'block';
        }
        
        function displayResults(data) {
            const resultsContent = document.getElementById('resultsContent');
            
            if (!data.chunks || data.chunks.length === 0) {
                showResults('لم يتم العثور على نتائج', 'no-results');
                return;
            }
            
            let html = '';
            
            data.chunks.forEach((chunk, index) => {
                const relevance = chunk.relevance_level;
                
                html += `
                    <div class="chunk-result">
                        <div class="chunk-header">
                            <div class="rank-badge">المرتبة ${chunk.rank}</div>
                            <div class="relevance-badge" style="background-color: ${relevance.color}">
                                ${relevance.level}
                            </div>
                            <div class="similarity-score">
                                ${(chunk.similarity_score * 100).toFixed(1)}% دلالي · BM25 ${chunk.bm25_score.toFixed(2)}
                            </div>
                        </div>
                        
                        <div class="chunk-metadata">
                            <div class="metadata-item">
                                <span class="metadata-label">المصدر:</span>
                                <span>${escapeHtml(chunk.metadata.citation)}</span>
                            </div>
                            <div class="metadata-item">
                                <span class="metadata-label">الملف:</span>
                                <span>${escapeHtml(chunk.metadata.filename)}</span>
                            </div>
                            <div class="metadata-item">
                                <span class="metadata-label">المقطع:</span>
                                <span>${chunk.metadata.chunk_number}/${chunk.metadata.total_chunks}</span>
                            </div>
                            <div class="metadata-item">
                                <span class="metadata-label">عدد الكلمات:</span>
                                <span>${chunk.word_count}</span>
                            </div>
                            <div class="metadata-item">
                                <span class="metadata-label">درجة الدمج (RRF):</span>
                                <span>${chunk.fused_score.toFixed(4)}</span>
                            </div>
                            <div class="metadata-item">
                                <span class="metadata-label">الصلة:</span>
                                <span>${relevance.description}</span>
                            </div>
                        </div>
                        
                        <div class="chunk-content">
                            <div class="content-preview">معاينة: ${escapeHtml(chunk.content_preview)}</div>
                            <div id="fullContent${index}" style="display: none;">
                                ${escapeHtml(chunk.content)}
                            </div>
                            <button class="expand-button" onclick="toggleContent(${index})">
                                عرض النص كاملاً
                            </button>
                        </div>
                    </div>
                `;
            });
            
            resultsContent.innerHTML = html;
            document.getElementById('resultsContainer').style.display = 'block';
        }
        
        function showResults(message, type) {
            const resultsContent = document.getElementById('resultsContent');
            const className = type === 'loading' ? 'loading' : 
                            type === 'error' ? 'error' : 'no-results';
            
            resultsContent.innerHTML = `<div class="${className}">${escapeHtml(message)}</div>`;
            document.getElementById('resultsContainer').style.display = 'block';
        }
        
        function setLoading(loading) {
            isLoading = loading;
            const button = document.getElementById('testButton');
            
            button.disabled = loading;
            button.textContent = loading ? 'جاري البحث... | Searching...' : '🔍 اختبر | Test';
        }
        
        function setQuery(query) {
            document.getElementById('queryInput').value = query;
            document.getElementById('queryInput').focus();
        }
        
        function toggleContent(index) {
            const content = document.getElementById(`fullContent${index}`);
            const button = content.nextElementSibling;
            
            if (content.style.display === 'none') {
                content.style.display = 'block';
                button.textContent = 'إخفاء النص';
            } else {
                content.style.display = 'none';
                button.textContent = 'عرض النص كاملاً';
            }
        }
        
        // Initialize
        window.onload = function() {
            document.getElementById('queryInput').focus();
        };
    </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/test_retrieval", methods=["POST"])
def test_retrieval_endpoint():
    data = request.get_json(silent=True) or {}
    query = str(data.get("query", "")).strip()
    try:
        n_results = max(1, min(int(data.get("n_results", 5)), 20))
    except (TypeError, ValueError):
        n_results = 5
    if not query:
        return jsonify({"success": False, "error": "الاستعلام فارغ | Query is empty"})
    try:
        return jsonify(test_retrieval(query, n_results))
    except Exception as e:  # surface errors in the UI
        return jsonify({"success": False, "error": f"خطأ في المعالجة | Processing error: {e}"})


@app.route("/system_info")
def system_info():
    return jsonify(
        {
            "rag_initialized": rag_system is not None,
            "total_chunks": len(rag_system.chunks) if rag_system else 0,
            "embedding_model": rag_system.model_name if rag_system else None,
            "reranker_model": rag_system.config.reranker_model if rag_system else None,
        }
    )


@app.route("/test", methods=["POST"])
def simple_test():
    """JSON endpoint for scripts: {"query": "..."} -> passages with scores."""
    data = request.get_json(silent=True) or {}
    if "query" not in data:
        return jsonify({"error": "Query parameter required"}), 400
    result = test_retrieval(str(data["query"]), 5)
    return jsonify(
        {
            "query": result["query"],
            "sources": [
                {
                    "content": c["content"],
                    "metadata": c["metadata"],
                    "distance": c["distance"],
                    "bm25_score": c["bm25_score"],
                    "fused_score": c["fused_score"],
                }
                for c in result["chunks"]
            ],
            "total_chunks": result["retrieved_count"],
        }
    )


if __name__ == "__main__":
    print("🚀 Loading models and index ...")
    initialize_rag_system()
    port = int(os.getenv("PORT", "5001"))
    print(f"🌐 http://localhost:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
