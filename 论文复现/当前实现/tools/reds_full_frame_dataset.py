"""Read REDS GOPs as resized full frames while preserving the valid RGB region."""

import importlib
import zipfile

import cv2
import numpy as np


def full_frame_dataset_type(dataset_type):
    preprocess = importlib.import_module("57_full_frame_preprocessing").frames_to_full_gop

    class FullFrameDataset(dataset_type):
        def __getitem__(self, index):
            row = self.rows[index]
            if self._zip is None:
                self._zip = zipfile.ZipFile(self.archive)
            frames = []
            for name in row["members"]:
                raw = np.frombuffer(self._zip.read(name), dtype=np.uint8)
                frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError(f"Cannot decode REDS frame {name}")
                frames.append(frame)
            video, mask, _ = preprocess(frames, self.crop_size)
            return {"video": video[0], "valid_mask": mask[0], "sequence": row["sequence"],
                    "start": row["start"]}

        def description(self):
            return {**super().description(), "crop": "none; aspect-ratio resize and pad to 256x256",
                    "loss_and_psnr_region": "valid resized RGB pixels"}

    return FullFrameDataset
