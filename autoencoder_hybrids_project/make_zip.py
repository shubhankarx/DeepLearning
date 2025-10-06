#!/usr/bin/env python3
import zipfile
from pathlib import Path

def make_zip():
    project_root = Path(__file__).parent
    zip_name = "autoencoder_hybrids.zip"

    files_to_zip = [
        "notebooks/autoencoder_hybrids.ipynb",
        "src/utils.py",
        "src/data.py",
        "src/model.py",
        "src/train.py",
        "src/latent.py",
        "src/hybrids.py",
        "src/viz.py",
        "requirements.txt",
        "make_zip.py"
    ]

    with zipfile.ZipFile(zip_name, 'w', zipfile.ZIP_DEFLATED) as zf:
        for file in files_to_zip:
            file_path = project_root / file
            if file_path.exists():
                zf.write(file_path, arcname=f"autoencoder_hybrids_project/{file}")
                print(f"Added: {file}")

    print(f"\n✓ Created {zip_name}")
    print(f"  Location: {project_root / zip_name}")

if __name__ == "__main__":
    make_zip()
