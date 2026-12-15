# Privacy Social Media — Frame

A consent-first social camera experience with a polished, responsive UI.

## Live UI preview (GitHub Pages)

The `docs/` directory contains a standalone static UI preview. It includes responsive navigation, animated page transitions, dashboard cards, sample consent workflows, recording-library filtering, and an optional local camera preview.

**Important:** GitHub Pages only hosts static files. The preview uses sample content; its consent buttons and recording controls are demonstrations. The camera preview runs in the browser only and does not upload video. It does not run the Flask backend, face recognition, authentication, database, or server-side recording features.

## Enable GitHub Pages

1. Open **Settings → Pages** in this repository.
2. Under **Build and deployment**, choose **GitHub Actions** as the source.
3. Open the **Actions** tab and wait for **Deploy Frame preview to GitHub Pages** to finish.
4. Your site will be available at `https://unnzzz.github.io/Privacy_Social_media/`.

The workflow deploys **only `docs/`**. It does not publish the Python app, database, face images, or recording folders.

## Run the full application

The original application is a Flask/Python project and needs a Python-capable host plus its dependencies and services (including FFmpeg/Redis where configured). GitHub Pages cannot run Python or provide a persistent database, webcam processing, or face-recognition runtime. Follow the local setup instructions below for development.

### Local development

- Python 3.8+
- FFmpeg installed and on `PATH`
- Redis for Celery tasks

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
flask run
```

Configure secrets and service URLs as environment variables; do not commit credentials, personal face images, databases, or recordings.

## Privacy / repository hygiene

The current repository has historically included local data files and face/recording assets. The Pages workflow intentionally excludes them from the published website, but files committed to a public Git repository remain publicly accessible in the repository history. Review the repository contents and remove any personal or sensitive data from Git history if it was not intended to be public. Deleting a file in a new commit does not erase earlier copies from Git history.

