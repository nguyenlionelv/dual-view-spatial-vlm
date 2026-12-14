"""Extract the selected VSI videos from local or streamed shards."""

import shutil
import tarfile
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

from src.data.vsi_dataset import make_splits, missing_videos, read_annotations


def prepare_dataset(settings, archive_dir=None, splits=None):
    from zstandard import ZstdDecompressor

    repo = "nyu-visionx/VSI-Train-10k"
    revision = settings["dataset_revision"]
    if splits is None:
        annotations = Path(settings["annotations"])
        if not annotations.is_file():
            from huggingface_hub import hf_hub_download

            annotations.parent.mkdir(parents=True, exist_ok=True)
            downloaded = hf_hub_download(
                repo, "vsi_train_10k.jsonl", repo_type="dataset", revision=revision
            )
            partial = annotations.with_suffix(".jsonl.part")
            shutil.copyfile(downloaded, partial)
            partial.replace(annotations)
        splits = make_splits(read_annotations(annotations), settings)
    root = Path(settings["video_root"])
    missing = missing_videos(splits, root)
    for index in range(9):
        if not missing:
            break
        name = f"vsi_train_shard_{index:03}.tar.zst"
        if archive_dir:
            source = (Path(archive_dir) / name).open("rb")
        else:
            from huggingface_hub import hf_hub_url

            url = hf_hub_url(repo, name, repo_type="dataset", revision=revision)
            source = urlopen(url, timeout=90)

        with (
            source,
            ZstdDecompressor().stream_reader(source) as stream,
            tarfile.open(fileobj=stream, mode="r|") as tar,
        ):
            for member in tar:
                video = PurePosixPath(member.name).as_posix()
                if not member.isfile() or video not in missing:
                    continue
                member = tarfile.data_filter(member, root)
                path = root / member.name
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = path.with_suffix(".mp4.part")
                with tar.extractfile(member) as clip, partial.open("wb") as out:
                    shutil.copyfileobj(clip, out)
                partial.replace(path)
                missing.remove(video)
                if not missing:
                    break
        print(f"{name}: {len(missing)} video(s) still needed", flush=True)
    return splits
