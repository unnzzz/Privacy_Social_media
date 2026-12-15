# ARC — Consent-first media sharing

A consent-first social camera experience with a polished, responsive UI.

## Live UI preview (GitHub Pages)

The `docs/` directory contains a standalone static UI preview. It includes responsive navigation, animated page transitions, dashboard cards, sample consent workflows, recording-library filtering, and an optional local camera preview.

**Important:** GitHub Pages only hosts static files. The preview uses sample content; its consent buttons and recording controls are demonstrations. The camera preview runs in the browser only and does not upload video. It does not run the Flask backend, face recognition, authentication, database, or server-side recording features.

## Enable GitHub Pages

1. Open **Settings → Pages** in this repository.
2. Under **Build and deployment**, choose **GitHub Actions** as the source.
3. Open the **Actions** tab and wait for **Deploy ARC preview to GitHub Pages** to finish.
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



## $0 hosting profile (prototype only)

The Render Blueprint in this branch now targets a **Free** web service and does not provision paid Render Postgres, Redis, workers, or a persistent disk. Before deploying, provide `DATABASE_URL` for a free external PostgreSQL project in the Render dashboard. A free Supabase or Neon database can be used for a prototype.

**Important limitations at $0:**
- Render Free web services sleep after 15 minutes idle and local files are erased on restart/redeploy.
- Render Free Postgres expires after 30 days, so it is intentionally not provisioned by this Blueprint.
- Supabase Free includes limited database/storage capacity and may pause inactive projects.
- This repository's current application still writes face enrollment images and video recordings to local folders, and imports heavyweight face-recognition / PyTorch dependencies at startup. It is **not safe or reliable to deploy real biometric data or recordings on this free profile**.
- The current server-side camera capture, global face-recognition gallery, and process-global recording state still require redesign. The $0 profile is for smoke tests and non-sensitive demo data only; it is not a production biometric service.

Do not upload real face images, face encodings, private recordings, or other sensitive personal data to the prototype. For a real launch, implement private object storage with per-user authorization, user-scoped recognition, browser-to-server capture, and persistent compute/storage. Those requirements cannot responsibly be met by this free-only configuration.


### Free-tier lightweight face-processing mode

The Render free deployment branch removes PyTorch, CUDA, dlib, and face-recognition packages that caused the Docker build to exceed 8 GB of memory. It uses OpenCV's CPU Haar cascade to blur detected faces only. It does **not** identify people, match enrolled identities, or determine consent. All detected faces are blurred as a conservative prototype behavior.

The free service uses ephemeral `/tmp` media paths. Do not store private recordings or biometric reference images there. The existing camera capture still expects a server-attached camera/device and needs browser upload/streaming redesign before this can be a real hosted recording workflow.
