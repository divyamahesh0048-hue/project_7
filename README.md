# DocPilot AI

A Streamlit document assistant that can index files and public webpage links. It can also search Wikipedia by name and show the matching page summary and image.

## Run locally

```bash
pip install -r requirements.txt
streamlit run main.py
```

Enter a Groq API key in the app sidebar to chat. A Gemini API key is optional and enables semantic embeddings.

## Publish a shareable web app

This repository is ready to deploy with Streamlit Community Cloud:

1. Sign in at https://share.streamlit.io/ with the GitHub account that can access this repository.
2. Choose **Create app** and select repository `divyamahesh0048-hue/project__5`, branch `main`, and main file path `main.py`.
3. Choose an available app URL and deploy.

The app link appears after Streamlit finishes deploying. Do not commit API keys or `marginalia_data`; both are excluded by `.gitignore`.
