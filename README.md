# DocPilot AI

A Streamlit document assistant for uploading PDF, DOCX, TXT, Markdown, and CSV files, searching their contents, and asking source cited questions.

## Run locally

1. Install Python 3.10 or newer.
2. Install dependencies: `python -m pip install -r requirements.txt`
3. Start the app: `streamlit run main.py`
4. Add a Groq API key in the sidebar Settings, or set `GROQ_API_KEY` in your environment.

A Gemini API key is optional. Add it in Settings or set `GEMINI_API_KEY` to enable semantic embeddings; keyword search works without it. Streamlit secrets can also be configured in `.streamlit/secrets.toml` using `GROQ_API_KEY = "your-key"` and optionally `GEMINI_API_KEY = "your-key"`. Keep that file private.

Documents, vectors, and chat history are stored locally in `marginalia_data/`. Set `MARGINALIA_DATA` to change the data directory.
