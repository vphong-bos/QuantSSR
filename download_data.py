trainval_meta = "https://d36yt3mvayqw5m.cloudfront.net/public/v1.0/v1.0-trainval_meta.tgz"
trainval01 = "https://motional-nuscenes.s3.amazonaws.com/public/v1.0/v1.0-trainval01_blobs.tgz"
trainval02 = "https://motional-nuscenes.s3.amazonaws.com/public/v1.0/v1.0-trainval02_blobs.tgz"
trainval03 = "https://motional-nuscenes.s3.amazonaws.com/public/v1.0/v1.0-trainval03_blobs.tgz"
trainval04 = "https://motional-nuscenes.s3.amazonaws.com/public/v1.0/v1.0-trainval04_blobs.tgz"
trainval05 = "https://motional-nuscenes.s3.amazonaws.com/public/v1.0/v1.0-trainval05_blobs.tgz"
trainval06 = "https://motional-nuscenes.s3.amazonaws.com/public/v1.0/v1.0-trainval06_blobs.tgz"
trainval07 = "https://motional-nuscenes.s3.amazonaws.com/public/v1.0/v1.0-trainval07_blobs.tgz"
trainval08 = "https://motional-nuscenes.s3.amazonaws.com/public/v1.0/v1.0-trainval08_blobs.tgz"
trainval09 = "https://motional-nuscenes.s3.amazonaws.com/public/v1.0/v1.0-trainval09_blobs.tgz"
trainval10 = "https://motional-nuscenes.s3.amazonaws.com/public/v1.0/v1.0-trainval10_blobs.tgz"
canbus = "https://d36yt3mvayqw5m.cloudfront.net/public/v1.0/can_bus.zip"
map_expansion = "https://d36yt3mvayqw5m.cloudfront.net/public/v1.0/nuScenes-map-expansion-v1.3.zip"

# Download and extract the data
import os
import shutil
import tarfile
import zipfile
import requests


def extract_archive(local_filepath, extract_to):
    if tarfile.is_tarfile(local_filepath):
        with tarfile.open(local_filepath, "r:*") as archive:
            archive.extractall(path=extract_to)
        return

    if zipfile.is_zipfile(local_filepath):
        with zipfile.ZipFile(local_filepath) as archive:
            archive.extractall(path=extract_to)
        return

    raise ValueError(f"Unsupported archive format: {local_filepath}")


def move_contents(src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for entry in os.listdir(src_dir):
        src_path = os.path.join(src_dir, entry)
        dst_path = os.path.join(dst_dir, entry)
        if os.path.isdir(src_path):
            if os.path.exists(dst_path):
                shutil.rmtree(dst_path)
            shutil.move(src_path, dst_path)
        else:
            if os.path.exists(dst_path):
                os.remove(dst_path)
            shutil.move(src_path, dst_path)


def organize_map_expansion(nuscenes_data_dir):
    maps_dir = os.path.join(nuscenes_data_dir, "maps")
    os.makedirs(maps_dir, exist_ok=True)

    expansion_src = os.path.join(nuscenes_data_dir, "expansion")
    if os.path.isdir(expansion_src):
        move_contents(expansion_src, os.path.join(maps_dir, "expansion"))
        os.rmdir(expansion_src)

    for folder_name in ("basemap", "prediction"):
        folder_path = os.path.join(nuscenes_data_dir, folder_name)
        if os.path.isdir(folder_path):
            continue

        nested_path = os.path.join(maps_dir, folder_name)
        if os.path.isdir(nested_path):
            shutil.move(nested_path, folder_path)


def download_and_extract(url, extract_to="."):
    os.makedirs(extract_to, exist_ok=True)

    local_filename = url.split("/")[-1]
    local_filepath = os.path.join(extract_to, local_filename)
    done_marker = os.path.join(extract_to, f".{local_filename}.done")

    if os.path.exists(done_marker):
        print(f"Skipping {url}; already downloaded and extracted.")
        return

    # Download the file
    print(f"Downloading {url}...")
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        with open(local_filepath, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)

    # Extract the file
    print(f"Extracting {local_filepath}...")
    try:
        extract_archive(local_filepath, extract_to)
    except Exception:
        if os.path.exists(local_filepath):
            os.remove(local_filepath)
        raise

    # Remove the downloaded archive file
    os.remove(local_filepath)
    with open(done_marker, "w", encoding="utf-8") as marker_file:
        marker_file.write("done\n")
    print(f"Finished processing {url}.")

if __name__ == "__main__":
    nuscenes_data_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "ssr/data/dataset/nuscenes",
    )

    canbus_data_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "ssr/data/dataset",
    )

    os.makedirs(nuscenes_data_dir, exist_ok=True)
    os.makedirs(canbus_data_dir, exist_ok=True)

    nuscenes_urls = [
        trainval_meta,
        trainval01,
        trainval02,
        trainval03,
        trainval04,
        trainval05,
        trainval06,
        trainval07,
        trainval08,
        trainval09,
        trainval10,
    ]

    for url in nuscenes_urls:
        download_and_extract(url, extract_to=nuscenes_data_dir)

    download_and_extract(map_expansion, extract_to=nuscenes_data_dir)
    organize_map_expansion(nuscenes_data_dir)
    download_and_extract(canbus, extract_to=canbus_data_dir)
