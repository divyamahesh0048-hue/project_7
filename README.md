# Nexora AI

Nexora AI is a Streamlit assistant for text, images, audio, documents, and public webpages. It includes saved conversations, AI tools, Wikipedia search, and image generation. The app opens directly into a local workspace without a login page.

## Run locally

```bash
pip install -r requirements.txt
streamlit run main.py
```

In **Settings**, add a Groq API key for text chat or a Gemini API key for Gemini text, image/audio analysis, embeddings, and image generation. Browser speech synthesis provides read-aloud.

The workspace database is `nexora.sqlite3`; indexed uploads are stored under `marginalia_data`. Both are excluded from source control. Since there is no login, anyone who can access a deployed instance can use that instance?s workspace.

## Deploy

Create a Streamlit Community Cloud app from this repository, branch `main`, and file `main.py`. Add provider API keys through the deployment secrets settings. Local database and file storage are not shared between app instances.

## Tests

```bash
python -m pytest -q
```
