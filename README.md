# AcneCare

Web-based CNN acne severity + skin type classification with a
Knowledge-Based System for basic skincare recommendations. Full Python
stack: Flask backend, TensorFlow/Keras models, server-rendered frontend
(Jinja2 + Bootstrap-free custom CSS).

## Current state

This is a **working, end-to-end skeleton**. Auth, upload, the inference
pipeline, KBS, history, and the admin dashboard all run today —
`app/ml/*` currently returns **mock predictions** (random but
distribution-shaped) so you can develop and demo the full flow before
your trained weights are wired in.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
python run.py
```

Visit http://localhost:5000. Register a normal account from the UI.

To create an admin account:
```bash
python create_admin.py "Nama Admin" admin@example.com password123
```

## Wiring in your real trained models

1. Uncomment `tensorflow`, `mediapipe`, `numpy` in `requirements.txt` and
   `pip install -r requirements.txt` again.
2. Drop checkpoints into:
   - `app/ml/weights/severity/best_efficientnetb0_seed{42,123,2026}.weights.h5`
   - `app/ml/weights/skin_type/best_resnet50_seed{42,123,2024}.weights.h5`
3. Set `USE_REAL_MODELS=true` in `.env`.
4. Restart the app. `app/ml/face_detection.py`, `severity_model.py`, and
   `skin_type_model.py` all switch from mock to real inference
   automatically based on this flag — no other code changes needed.

The EfficientNetB0 `weights="imagenet"`-before-`load_weights()` fix
(documented root cause of a past reproducibility bug) is already baked
into `severity_model.py`.

## Project structure

```
app/
  ml/            face detection, severity model, skin type model, pipeline
  kbs/           rules.py — Modul 1 (skin type) + Modul 2 (severity)
  auth/          register/login/logout
  main/          landing page + user dashboard
  analysis/      upload -> analyze -> result -> history
  admin/         aggregate-only stats (no per-user history, by design)
  templates/     Jinja2 templates
  static/        css/js
```

## KBS rules — please verify

`app/kbs/rules.py` has a draft notice at the top: the exact rule wording
(ST-01..03, SV-01..04) was reconstructed from the KBS-redesign decisions
on file, not copied from a finalized thesis table. Cross-check product
categories, avoid-lists, and referral thresholds against your actual
Tabel KBS before treating this as final — it's exactly what an examiner
will probe in 3.6.3.

## Not yet built

- Password reset flow
- Admin account management (KF requires admin can manage accounts, not
  just view stats)
- Automated tests
- Production WSGI/deployment config (this is dev-server only)
