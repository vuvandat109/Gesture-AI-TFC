# Deploy Gesture AI TF-C to Vercel

## Before importing the repository

Create a PostgreSQL database with a provider such as Neon. Save its pooled or direct connection string privately. Vercel Functions use temporary filesystems, so SQLite cannot keep accounts reliably between function instances.

The Vercel deployment bundle excludes training checkpoints, training scripts, test data, and development documentation. It keeps `models/gesture_real_v1.joblib`, which the application loads for inference.

## Import the GitHub project

1. Sign in to Vercel and choose **Add New → Project**.
2. Import `vuvandat109/Gesture-AI-TFC` from GitHub.
3. Keep the root directory at the repository root. Let Vercel detect the Flask application and Python runtime.
4. Set these Project Environment Variables for Production and Preview as needed:
   - `DATABASE_URL`: the PostgreSQL connection string.
   - `SECRET_KEY`: a long random value. Generate one locally with `python -c "import secrets; print(secrets.token_hex(32))"`.
   - `COOKIE_SECURE`: `1`.
   - `VERCEL_SUPPORT_LARGE_FUNCTIONS`: `1` if the build reports that the Python function exceeds the standard package-size limit.
5. Deploy the project.

Never put the real database connection string or secret key in GitHub, source files, or screenshots.

## Verify the deployed app

1. Open `https://<your-domain>/api/health`.
2. Confirm `status` is `ok`, `model_ready` is `true`, the model name contains `TF-C`, and `account_storage` is `postgresql`.
3. Register a test account and log in.
4. Upload a valid CSV or Sensor Logger ZIP smaller than 4 MB and confirm that a prediction is returned.
5. Redeploy or open a fresh function instance, then log in again to confirm that the PostgreSQL account remains available.

## Limits and troubleshooting

- The application accepts sensor uploads up to 4 MB on Vercel. Locally, it retains the 5 MB limit. This leaves room for multipart form data under the Vercel Function request-body limit.
- The model file `models/gesture_real_v1.joblib` must remain in the repository and in the deployment package.
- If the build reports an oversized function package, set `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` in the Vercel project and redeploy. This project depends on PyTorch for inference.
- If health reports `account_storage` as `sqlite`, `DATABASE_URL` is missing from the active Vercel environment. Add the variable and redeploy before creating accounts.
- Deployment instructions do not prove that a live deployment succeeded. Record the deployed URL and verify the steps above after Vercel reports Ready.
