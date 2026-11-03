"""Build the RefCOCO / RefCOCO+ / RefCOCOg-UMD *validation* manifests used by
`src/notebooks/refcoco_eval.ipynb`.

Annotations come from the public Hugging Face datasets `jxu124/refcoco`,
`jxu124/refcocoplus` and `jxu124/refcocog` ("validation" split); images are the
COCO train2014 JPEGs, downloaded from images.cocodataset.org. The expected
reference / image / expression counts are asserted, so a wrong split fails loudly.

Output (under --data-root, default $CAFT_DATA_ROOT or ./data):
    eval/coco_train2014/*.jpg              # shared by all three datasets
    eval/<dataset>/manifest.json           # one entry per referring expression

Usage:
    python build_refcoco_manifest.py --dataset refcoco
    python build_refcoco_manifest.py --dataset all
"""
import argparse
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

COCO_IMAGE_URL = "http://images.cocodataset.org/train2014/"

# name -> (HF repo, parquet file, #refs, #images, #expressions)
DATASETS = {
    "refcoco": ("jxu124/refcoco", "data/validation-00000-of-00001-bfeafdc84ca37aa2.parquet", 3811, 1500, 10834),
    "refcoco_plus": ("jxu124/refcocoplus", "data/validation-00000-of-00001-8c57d66282bc60c9.parquet", 3805, 1500, 10758),
    "refcocog_umd": ("jxu124/refcocog", "data/validation-00000-of-00001-15168dfe7b5961e5.parquet", 2573, 1300, 4896),
}


def build(name, data_root, download_images=True):
    import pandas as pd
    from huggingface_hub import hf_hub_download

    repo_id, parquet, n_refs, n_images, n_expr = DATASETS[name]
    eval_root = os.path.join(data_root, "eval")
    image_dir = os.path.join(eval_root, "coco_train2014")
    out_dir = os.path.join(eval_root, name)
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_parquet(hf_hub_download(repo_id=repo_id, filename=parquet, repo_type="dataset"))
    assert len(df) == n_refs, f"{name}: expected {n_refs} refs, got {len(df)}"

    manifest, file_names = [], set()
    for _, row in df.iterrows():
        ann = json.loads(row["raw_anns"])
        info = json.loads(row["raw_image_info"])
        file_names.add(info["file_name"])
        for sent in row["sentences"]:
            manifest.append({
                "sample_id": len(manifest),
                "ref_id": int(row["ref_id"]),
                "sent_id": int(sent["sent_id"]),
                "file_name": info["file_name"],
                "sentence": sent["sent"],
                "height": info["height"],
                "width": info["width"],
                "segmentation": ann["segmentation"],
                "iscrowd": ann.get("iscrowd", 0),
            })
    assert len(file_names) == n_images, f"{name}: expected {n_images} images, got {len(file_names)}"
    assert len(manifest) == n_expr, f"{name}: expected {n_expr} expressions, got {len(manifest)}"

    if download_images:
        missing = [f for f in sorted(file_names) if not os.path.exists(os.path.join(image_dir, f))]
        print(f"[{name}] downloading {len(missing)} / {len(file_names)} images")

        def fetch(fn):
            dst = os.path.join(image_dir, fn)
            urllib.request.urlretrieve(COCO_IMAGE_URL + fn, dst + ".part")
            os.replace(dst + ".part", dst)  # never leave a truncated JPEG behind

        with ThreadPoolExecutor(max_workers=16) as ex:
            list(ex.map(fetch, missing))

    path = os.path.join(out_dir, "manifest.json")
    with open(path, "w") as f:
        json.dump(manifest, f)
    print(f"[{name}] {n_refs} refs / {n_images} images / {len(manifest)} expressions -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    ap.add_argument("--data-root", default=os.environ.get("CAFT_DATA_ROOT", "./data"))
    ap.add_argument("--manifest-only", action="store_true", help="skip the image download")
    args = ap.parse_args()
    for ds in (DATASETS if args.dataset == "all" else [args.dataset]):
        build(ds, args.data_root, download_images=not args.manifest_only)
