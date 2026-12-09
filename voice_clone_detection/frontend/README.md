# VoxGuard frontend

React + Vite interface connected to the project's FastAPI detector and encrypted speaker-profile services.

## Run the connected app on Windows

Stop any older Streamlit or API process first. In a new PowerShell window opened at the project root, load the existing user-level encryption key and start FastAPI with the isolated Python 3.12 runtime:

```powershell
$env:VOXGUARD_EMBEDDING_KEY = [Environment]::GetEnvironmentVariable('VOXGUARD_EMBEDDING_KEY', 'User')
& "$env:LOCALAPPDATA\VoxGuard\speaker-check-x64\Scripts\python.exe" -m pip install -r streamlit_requirements.txt
& "$env:LOCALAPPDATA\VoxGuard\speaker-check-x64\Scripts\python.exe" -m uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

Run the install line once after updating dependencies. It requires access to the configured Python package index.

In another PowerShell window:

```powershell
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite (normally `http://127.0.0.1:5173`). Vite forwards `/api` requests to FastAPI on port 8000. The API and Streamlit application use the same project database and must use the same existing encryption key to read enrolled profiles.

If you use the Streamlit interface directly, its recovery command is:

```powershell
$env:VOXGUARD_EMBEDDING_KEY = [Environment]::GetEnvironmentVariable('VOXGUARD_EMBEDDING_KEY', 'User')
& "$env:LOCALAPPDATA\VoxGuard\speaker-check-x64\Scripts\python.exe" -m streamlit run streamlit_app.py
```

## Connected pages

- `/dashboard`: counts and recent analysis records from persistent history, plus API and encryption status.
- `/detect`: uploads or records audio and calls the existing RF, calibrated SVM, and CNN detector through `POST /api/detect`.
- `/register`: creates encrypted profiles from at least two consented WAV, FLAC, or OGG samples; lists and deletes saved profiles.
- `/verify`: compares an incoming voice with an enrolled profile, runs synthetic-speech detection, combines the evidence, and displays the resulting security guidance.
- `/history`: loads persistent records from `GET /api/history` and exports the current filtered rows as CSV.
- `/security`: response actions are an illustrative UI simulation and do not change real calls, accounts, or access controls.

Speaker similarity is not a probability, and identity outcomes remain `UNCERTAIN` until a verification threshold is validated. Do not interpret a `REAL` spoof-detection result as proof of identity.

## Production bundle

```powershell
npm run build
npm run preview
```

Set `VITE_API_BASE_URL` to the deployed FastAPI origin when hosting the frontend separately. Restrict FastAPI CORS origins before deployment; the API currently allows all origins for local development.
