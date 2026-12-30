"""Build the source archive from a fixed allowlist. No user uploads or secrets."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import gzip
import hashlib

FILES = """
Dockerfile .dockerignore compose.yaml
.github/workflows/test.yml .gitignore .gitattributes .streamlit/config.toml
app.py brand.svg pulse.svg guide.py conversation.py comparison.py engine.py onboarding.py
risk_view.py shaking.py collect_shaking.py train_shaking.py test_platform.py check_usgs.py
build_release.py countries.txt snapshot.json README.md start.cmd requirements.txt packages.txt
models/data_preprocessing_pipeline.py models/data_preprocessing_pipeline.pkl.gz
models/lgb_damage_model.pkl models/shaking_v2.json models/shaking_v2.txt
""".split()+[f"training_usgs/{year}.csv" for year in range(2018,2026)]

if __name__=="__main__":
    with gzip.open("models/data_preprocessing_pipeline.pkl.gz") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()=="2b94566f382c4bc36f007dc71cf1117a9225ff01b3903a66d5093cd7e1f64b71"
    out=Path("ImpactSense.zip")
    tmp=out.with_suffix(".tmp.zip")
    with ZipFile(tmp,"w",ZIP_DEFLATED,compresslevel=2) as z:
        for name in FILES:
            assert Path(name).stat().st_size < 100*1024**2
            z.write(name)
    with ZipFile(tmp) as z:
        assert z.testzip() is None
    tmp.replace(out)
    print(len(FILES),"files verified",out.stat().st_size,"bytes")
