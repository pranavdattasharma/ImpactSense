# ImpactSense

Explore USGS earthquake records, compare two LightGBM models and download event reports. This educational app does not predict future earthquakes or confirm losses.

## Run and deploy

### Local Docker deployment

Start Docker Desktop in Linux container mode. In the folder containing compose.yaml run:

```sh
docker compose up -d --build --wait
docker compose ps
```

Open http://127.0.0.1:8503. Only the loopback interface is published. The container runs as an unprivileged user with a two-CPU limit and 1536 MiB memory limit. Set IMPACTSENSE_PORT to use another host port. Docker Desktop and the host Ollama process use additional resources outside this limit.

- Stop with `docker compose stop`. Resume with `docker compose start`.
- After editing the code, run `docker compose up -d --build --wait` again.
- View recent logs with `docker compose logs --tail 50 dashboard`.
- Run the regression suite with `docker compose exec -T dashboard python -m unittest test_platform`. Run `docker compose exec -T dashboard python check_usgs.py` for live checks.

The dashboard uses host.docker.internal for optional Ollama chat. The built-in guide, both models and comparison explanations run without Ollama. This is a local deployment. Do not expose the container or Ollama directly to the public internet.

### Native Python

Use Python 3.13. From the project root, create and activate a virtual environment, then run:

```sh
python -m pip install -r requirements.txt
python -m unittest test_platform
python -m streamlit run app.py
```

For GitHub, extract ImpactSense.zip and commit the extracted files, including .streamlit/config.toml and models/data_preprocessing_pipeline.pkl.gz. Do not commit the ZIP, local environments or the large uncompressed pipeline. The compressed pipeline loads directly. Its decompressed SHA-256 is 2b94566f382c4bc36f007dc71cf1117a9225ff01b3903a66d5093cd7e1f64b71. Only load trusted model files.

For Streamlit hosting select the repository, Python 3.13 and app.py at the repository root. requirements.txt and packages.txt list the Python and Debian system dependencies. Check that the host can reach USGS. No API key is needed. Use Sample for a smoke test. The optional GitHub Actions workflow runs manually. Verify your hosting and CI usage limits before running remote jobs.

## Compare the same earthquake

Select Live, History, Sample or CSV, then **Compare → Event**. Both cards use the selected row. V1 is a formula-derived score and V2 is estimated peak shaking. Equal numbers do not imply agreement. Expand contributions to see feature groups and their signed effects. The explanation uses local Tree SHAP results and plain-language templates, even on hosts without Ollama. Download the comparison, or open Report for the complete briefing. Assistant also answers “Why do V1 and V2 differ for this event?”

## V2 shaking model

Live and History open with **V2 shaking**. Choose **Active model → V1 potential** in the sidebar to compare the original model. Sample and CSV start with V1. Filters, High counts, country matches, analysis, feature contributions, reports and chat follow the selected model. Records and exports identify ActiveModel, ActiveValue and ActiveBand and preserve both EstimatedMMI and ShakingBand (V2) and Score and Band (V1). V2 estimates event-level peak Modified Mercalli intensity, not site-level exposure or actual damage. Low (<4), Moderate (4 to below 6), and High (6+) are app display groups. Gray means magnitude or depth outside training coverage. Such events remain visible and unranked in V2. Chat resets on model changes.

The bundled training_usgs CSVs are derived from the [USGS earthquake catalog](https://earthquake.usgs.gov/fdsnws/event/1/) with producttype=shakemap, eventtype=earthquake and minimum magnitude 2.5. Of 14,858 rows, 1,059 with zero MMI were excluded. Features are magnitude, depth, latitude and longitude only. The target is USGS ShakeMap MMI, itself an estimate. Read the [USGS limitations](https://earthquake.usgs.gov/data/shakemap/disclaimer.php). Published ShakeMaps are selective. Accuracy may differ by region, reporting network, or event sequence. Building vulnerability, population and loss records are not modeled.

Run `python train_shaking.py` to reproduce the separate V2 model and metrics from the bundled tables. To retrieve new copies, run `python collect_shaking.py` in a fresh directory with the script. Existing years are skipped. The catalog may be revised. Training uses 11,898 events from 2018–24, including 9,353 below M5.5. A chronological 2025 holdout contains 1,901 events. V1 scores and magnitude alone were independently mapped to MMI by isotonic regression fitted on training records only. V1 used its original preprocessing, including fallback encoding of unseen magnitude types. See models/shaking_v2.json for metrics, including raw holdout predictions beyond the training range that are withheld in the UI.

| 2025 mean absolute error in MMI units | V1 mapped | Magnitude alone | V2 |
|---|---:|---:|---:|
| All 1,901 events | 0.853 | 0.901 | 0.504 |
| 1,456 below M5.5 | 0.795 | 0.879 | 0.462 |
| 445 at or above M5.5 | 1.045 | 0.972 | 0.643 |

**Relative magnitude** is an optional map-only comparison for Live and History. Magnitude cutoffs approximate thirds of the full retrieved event list, keeping ties together. Sidebar filters do not recompute the cutoffs. A changed feed or query may change a relative label. Records and CSV exports keep this comparison in RelativeMagnitude. V1 was trained on M5.5–9.1, and its first magnitude split is M5.505. Predictions below that range can cluster. Relative magnitude is not a damage estimate.

Run `python -m unittest test_platform` for offline regression tests. Run `python check_usgs.py` to exercise both models with current USGS data and the February 2023 catalog.

The Epicenters color key counts Low, Moderate and High scores, including empty groups. **Practice all colors** opens three fictional events for comparison. Switch off **Practice all three bands** to restore the saved sample. The country panel only lists matches for High events (score ≥ 6). Place names may refer to nearby or offshore events, and do not establish national risk or observed damage. Both chats offer suggested wording for common questions. LightGBM inference and Ollama requests use two threads each. No additional models, paid APIs or audio services are required.

Each new session starts on Welcome. Choose **Take the guided tour** for six hands-on steps using seven saved USGS events. **Back** revisits the previous step, **Exit tour** leaves you in Sample, and **Finish and open live** switches to recent events. Use the sidebar to revisit Welcome, replay the tour, search Glossary or open About & FAQ. On small screens use the upper-left arrow to show the sidebar. **Ask ImpactSense** opens the floating app guide. Use the dashboard Assistant for event-specific questions.

Open **App guide** in the sidebar for instructions even before choosing a dataset. In **Assistant**, use the suggested questions or ask about a feature, the current event or the filtered records. Try “Which earthquake was strongest?” followed by “What was its depth?” Use **Clear chat** to reset. Common questions use the local guide and data directly. Other questions send relevant guide excerpts, the current report and up to six recent messages to local Ollama. If it is unavailable, the assistant offers related guide entries.

On Windows, start.cmd uses the activated environment or .venv and serves the dashboard at http://127.0.0.1:8517.

USGS summary feeds refresh every two minutes while the live dashboard is open. If the feed fails the bundled M4.5+ snapshot is labeled with its original timestamp. History uses the USGS FDSN catalog and returns the latest 5,000 events per query. Narrow the UTC range for larger searches. Map tiles require internet access. CSV mode accepts the original eight fields listed in the downloadable template.

Select an event under Analysis for local Tree SHAP contributions. Report creates a plain-text briefing for the current selection and Records exports predictions. The assistant uses Ollama with qwen3:0.6b on localhost. Install the model with `ollama pull qwen3:0.6b` if missing. Generated answers can contain errors. Check them against the report.

V1 learned a synthetic target equal to 0.6 × magnitude + 2 × (700 − depth)/700. The original thresholds are 4 and 6. Scores can saturate outside training coverage and cannot establish local safety or losses. The density layer counts events, without population weighting.

