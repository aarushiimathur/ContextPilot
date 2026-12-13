import shutil
from pathlib import Path

import numpy as np

from PIL import Image, ImageDraw

from contextpilot.multimodal_schemas import (
    ImageInput,
    MultimodalOptimizationRequest
)

from contextpilot.preprocessing.image_processor import (
    ImageProcessor
)

from contextpilot.encoders.image_encoder import (
    ImageEncoder
)


ROOT = Path(__file__).resolve().parent

IMAGE_DIR = ROOT / "data" / "samples" / "images"


def create_chart(path, title, values, color):

    image = Image.new(
        "RGB",
        (640, 480),
        "white"
    )

    draw = ImageDraw.Draw(image)

    draw.text(
        (180, 25),
        title,
        fill="black"
    )

    draw.line(
        (70, 70, 70, 410),
        fill="black",
        width=3
    )

    draw.line(
        (70, 410, 590, 410),
        fill="black",
        width=3
    )

    labels = ["Q1", "Q2", "Q3", "Q4"]

    for index, value in enumerate(values):

        x = 110 + index * 120

        height = int(value * 2.5)

        draw.rectangle(
            (x, 410 - height, x + 65, 410),
            fill=color
        )

        draw.text(
            (x + 10, 390 - height),
            str(value),
            fill="black"
        )

        draw.text(
            (x + 15, 425),
            labels[index],
            fill="black"
        )

    image.save(path)


def generate_sample_images():

    IMAGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    revenue_path = IMAGE_DIR / "revenue.png"

    duplicate_path = IMAGE_DIR / "revenue_duplicate.png"

    similar_path = IMAGE_DIR / "revenue_similar.png"

    profit_path = IMAGE_DIR / "profit.png"

    unrelated_path = IMAGE_DIR / "unrelated.png"

    create_chart(
        revenue_path,
        "Quarterly Revenue",
        [50, 65, 80, 100],
        "steelblue"
    )

    shutil.copyfile(
        revenue_path,
        duplicate_path
    )

    create_chart(
        similar_path,
        "Quarterly Revenue",
        [50, 65, 80, 100],
        "royalblue"
    )

    create_chart(
        profit_path,
        "Quarterly Profit",
        [20, 35, 25, 40],
        "seagreen"
    )

    image = Image.new(
        "RGB",
        (640, 480),
        "lightblue"
    )

    draw = ImageDraw.Draw(image)

    draw.ellipse(
        (120, 80, 520, 400),
        fill="orange"
    )

    image.save(unrelated_path)

    return [
        revenue_path,
        duplicate_path,
        similar_path,
        profit_path,
        unrelated_path
    ]


def main():

    paths = generate_sample_images()

    captions = [
        "Quarterly revenue chart",
        "Quarterly revenue chart",
        "Quarterly revenue chart with different colors",
        "Quarterly profit chart",
        "Orange circle on blue background"
    ]

    request = MultimodalOptimizationRequest(

        query="How did quarterly revenue change?",

        context=(
            "Revenue increased from Q1 to Q4. "
            "The company reported consistent revenue growth."
        ),

        images=[
            ImageInput(
                image_id=f"IMG{index + 1:03}",
                path=path,
                caption=caption
            )
            for index, (path, caption)
            in enumerate(zip(paths, captions))
        ],

        token_budget=128,

        max_images=3
    )

    print("\n========== MULTIMODAL INPUT ==========")

    print("Query:", request.query)

    print("Text context:", request.context)

    print("Image count:", len(request.images))

    processor = ImageProcessor()

    print("\n========== IMAGE PREPROCESSING ==========")

    for image in request.images:

        info = processor.get_image_info(
            image.path
        )

        tensor = processor.preprocess(
            image.path
        )

        print("\nImage:", image.image_id)

        print("Filename:", image.path.name)

        print("Original dimensions:",
              info["width"], "x", info["height"])

        print("Tensor shape:", tuple(tensor.shape))

        print("File size:", info["size_bytes"], "bytes")

    print("\n========== LOADING MOBILENETV2 ==========")

    encoder = ImageEncoder(
        processor=processor
    )

    embeddings = encoder.encode_batch(
        [image.path for image in request.images]
    )

    print("Model:", encoder.model_name)

    print("Embedding dimension:",
          encoder.embedding_dimension)

    print("Batch shape:", embeddings.shape)

    print("\n========== EMBEDDING NORMS ==========")

    print(
        np.linalg.norm(
            embeddings,
            axis=1
        )
    )

    # Embeddings are normalized, so dot product
    # is equivalent to cosine similarity.

    similarity_matrix = np.clip(
        embeddings @ embeddings.T,
        -1.0,
        1.0
    )

    print("\n========== IMAGE SIMILARITY MATRIX ==========")

    np.set_printoptions(
        precision=4,
        suppress=True
    )

    print(similarity_matrix)

    print("\n========== SIMILARITY TO REVENUE IMAGE ==========")

    for index, image in enumerate(request.images):

        print(
            f"{image.image_id} | "
            f"{image.path.name} | "
            f"Similarity: {similarity_matrix[0, index]:.4f}"
        )


if __name__ == "__main__":

    main()
