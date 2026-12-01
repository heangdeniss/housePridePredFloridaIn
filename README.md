# Florida House Price Predictor

Neural-network house price estimator, available as a Streamlit app and as a static browser frontend.

## Layout

```
app/         Streamlit app
data/        trained models and Redfin CSV
frontend/    static HTML/CSS/JS site (GitHub Pages)
notebooks/   training and scraping notebooks
scripts/     export trained weights to the frontend
tests/       JS-vs-Python prediction check
```

## Linux setup (automatic venv)

```bash
./setup.sh
source .venv/bin/activate
streamlit run app/nn_app.py
```

`setup.sh` creates `.venv/`, installs CPU-only PyTorch (small download on Linux) and everything in `requirements.txt`. Data paths are resolved from the script location, so the app works from any directory.

## Browser frontend

Open `frontend/index.html` directly, or serve just that folder:

```bash
python3 -m http.server 8000 --directory frontend
```

Then visit `http://localhost:8000`. Neural-network predictions run in the browser using weights exported from the `.joblib` files via `notebooks/housePricePred.ipynb`. After changing the model, regenerate the browser data with:

```bash
.venv/bin/python scripts/export_model.py
```

Check the JS math against `nn_app.py` with `node tests/test_frontend.js`.

## GitHub Pages hosting

Push to GitHub, then in the repository go to **Settings → Pages → Build and deployment**, set **Source: Deploy from a branch**, choose `main` / `/frontend`, and save.
