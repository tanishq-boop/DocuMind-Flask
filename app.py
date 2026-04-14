import logging
from dataclasses import asdict, dataclass
from typing import Any, Dict, List

from flask import Flask, jsonify, render_template, request

from engine import RAGEngine

# Configure logging
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s in %(module)s: %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Initialize a single RAGEngine instance (in‑memory store)
rag_engine = RAGEngine()

@dataclass
class UploadResponse:
    message: str
    num_pages: int
    num_chunks: int

@dataclass
class AskResponse:
    query: str
    results: List[Dict[str, Any]]
    answer: str


def parse_top_k(raw_top_k: Any) -> int:
    """Validate and normalize the requested top-k value."""
    if raw_top_k is None:
        return 3

    try:
        top_k = int(raw_top_k)
    except (TypeError, ValueError) as exc:
        raise ValueError("top_k must be an integer.") from exc

    if top_k < 1:
        raise ValueError("top_k must be greater than 0.")

    return top_k

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_pdf():
    """Accept a PDF file, extract text, embed and store it in memory."""
    if 'file' not in request.files:
        logger.warning('No file part in request')
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        logger.warning('No selected file')
        return jsonify({'error': 'No selected file'}), 400
    try:
        num_pages, num_chunks = rag_engine.ingest_pdf(file.read())
        logger.info('Uploaded %s – %d pages, %d chunks stored', file.filename, num_pages, num_chunks)
        resp = UploadResponse(message='File processed successfully', num_pages=num_pages, num_chunks=num_chunks)
        return jsonify(asdict(resp)), 200
    except ValueError as e:
        logger.warning('Invalid PDF upload: %s', e)
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        logger.exception('Failed to process PDF')
        return jsonify({'error': str(e)}), 500

@app.route('/ask', methods=['POST'])
def ask_query():
    """Receive a natural‑language query and return top‑k relevant passages along with GenAI answer."""
    data = request.get_json(silent=True)
    if not data or 'query' not in data:
        logger.warning('Invalid query payload')
        return jsonify({'error': 'JSON body with \"query\" required'}), 400
    query = str(data['query']).strip()
    if not query:
        logger.warning('Empty query payload')
        return jsonify({'error': 'query must be a non-empty string'}), 400

    try:
        top_k = parse_top_k(data.get('top_k', 3))
        results = rag_engine.search(query, top_k=top_k)
        
        # Generate the LLM answer
        chunks = [res['chunk'] for res in results]
        answer = rag_engine.generate_answer(query, chunks)
        
        resp = AskResponse(query=query, results=results, answer=answer)
        logger.info('Query processed – "%s" returned %d results', query, len(results))
        return jsonify(asdict(resp)), 200
    except ValueError as e:
        logger.warning('Invalid query request: %s', e)
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        logger.exception('Search failed')
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
