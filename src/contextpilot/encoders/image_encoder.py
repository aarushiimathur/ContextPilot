import numpy as np

import torch
import torch.nn.functional as F

from torchvision.models import (
    mobilenet_v2,
    MobileNet_V2_Weights
)

from contextpilot.preprocessing.image_processor import (
    ImageProcessor
)


class ImageEncoder:

    def __init__(
        self,
        device="cpu",
        batch_size=16,
        processor=None
    ):

        if batch_size <= 0:

            raise ValueError(
                "Batch size must be positive"
            )

        self.device = torch.device(device)

        self.batch_size = batch_size

        self.model_name = "MobileNetV2"

        self.processor = (
            processor
            if processor is not None
            else ImageProcessor()
        )

        weights = MobileNet_V2_Weights.DEFAULT

        model = mobilenet_v2(
            weights=weights
        )

        # Retain feature extractor only

        self.model = model.features

        self.model = self.model.to(self.device)

        self.model.eval()

        # Freeze pretrained parameters

        for parameter in self.model.parameters():

            parameter.requires_grad = False

    @property
    def embedding_dimension(self):

        return 1280

    def encode(self, image_path):

        return self.encode_batch(
            [image_path]
        )[0]

    def encode_batch(self, image_paths):

        image_paths = list(image_paths)

        if not image_paths:

            return np.empty(
                (0, self.embedding_dimension),
                dtype=np.float32
            )

        all_embeddings = []

        with torch.inference_mode():

            for start in range(
                0,
                len(image_paths),
                self.batch_size
            ):

                batch_paths = image_paths[
                    start:start + self.batch_size
                ]

                batch = self.processor.preprocess_batch(
                    batch_paths
                )

                batch = batch.to(self.device)

                features = self.model(batch)

                pooled = F.adaptive_avg_pool2d(
                    features,
                    output_size=(1, 1)
                )

                embeddings = pooled.flatten(
                    start_dim=1
                )

                embeddings = F.normalize(
                    embeddings,
                    p=2,
                    dim=1
                )

                all_embeddings.append(
                    embeddings.cpu().numpy()
                )

        return np.concatenate(
            all_embeddings,
            axis=0
        )
