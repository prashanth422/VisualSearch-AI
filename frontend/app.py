
from __future__ import annotations

import os
import json
import subprocess
import tempfile
from pathlib import Path

import httpx
import streamlit as st


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

API_URL = os.getenv(
    "VISUAL_SEARCH_API_URL",
    "https://visualsearch-ai-7cqa.onrender.com"
).rstrip("/")

PROJECT_DIR = Path(__file__).resolve().parents[1]
TF_PYTHON = PROJECT_DIR / ".venv-tf" / "Scripts" / "python.exe"
CLASSIFIER_SCRIPT = PROJECT_DIR / "predict_image_json.py"


# --------------------------------------------------
# PAGE SETUP
# --------------------------------------------------

st.set_page_config(
    page_title="VisualSearch AI",
    page_icon="🔍",
    layout="wide"
)

st.title("VisualSearch AI")
st.caption(
    "AI-powered product classification, object detection "
    "and hybrid visual search"
)


# --------------------------------------------------
# MODULE 1: PRODUCT CLASSIFICATION
# --------------------------------------------------

st.header("AI Product Classification")

st.write(
    "Upload a product image to identify whether it belongs "
    "to the shoes, bags, or watches category."
)

product_image = st.file_uploader(
    "Upload a product image",
    type=["jpg", "jpeg", "png"],
    key="classifier_upload"
)

if product_image and st.button(
    "Classify Product",
    type="primary",
    key="classify_product_button"
):

    temp_path = None

    try:
        if not TF_PYTHON.exists():
            st.error(
                "The local TensorFlow environment is unavailable. "
                "Cloud classification needs a cloud-compatible "
                "TensorFlow setup and model file."
            )

        elif not CLASSIFIER_SCRIPT.exists():
            st.error("Classifier script was not found.")

        else:
            with tempfile.NamedTemporaryFile(
                suffix=Path(product_image.name).suffix,
                delete=False
            ) as temp:

                temp.write(product_image.getvalue())
                temp_path = Path(temp.name)

            with st.spinner(
                "TensorFlow is analyzing your product image..."
            ):

                result = subprocess.run(
                    [
                        str(TF_PYTHON),
                        str(CLASSIFIER_SCRIPT),
                        str(temp_path)
                    ],
                    capture_output=True,
                    text=True,
                    timeout=120,
                    cwd=str(PROJECT_DIR)
                )

            if result.returncode == 0:

                output = json.loads(
                    result.stdout.strip().splitlines()[-1]
                )

                col1, col2 = st.columns(2)

                with col1:
                    st.image(
                        product_image,
                        caption="Uploaded product",
                        width="stretch"
                    )

                with col2:
                    st.success(
                        f"Predicted category: "
                        f"{output['category'].title()}"
                    )

                    st.metric(
                        "Prediction confidence",
                        f"{output['confidence'] * 100:.2f}%"
                    )

                    st.write("Category probabilities")

                    for category, score in output[
                        "probabilities"
                    ].items():

                        st.progress(
                            float(score),
                            text=(
                                f"{category.title()}: "
                                f"{score * 100:.2f}%"
                            )
                        )

            else:
                st.error("Product classification failed.")

                if result.stderr:
                    st.code(result.stderr[-3000:])

    except subprocess.TimeoutExpired:
        st.error("Classification timed out. Please try again.")

    except Exception as error:
        st.error(f"Error: {error}")

    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink(missing_ok=True)


st.divider()


# --------------------------------------------------
# MODULE 2: VISUAL SEARCH API CONNECTION
# --------------------------------------------------

st.header("Hybrid Visual Search")

st.caption(
    "CLIP semantic retrieval combined with YOLO object constraints"
)

try:
    health_response = httpx.get(
        f"{API_URL}/health",
        timeout=120
    )

    health_response.raise_for_status()
    health = health_response.json()

    st.success("Visual Search API connected successfully.")

    health_col1, health_col2, health_col3 = st.columns(3)

    health_col1.metric(
        "API Status",
        health.get("status", "unknown").title()
    )

    health_col2.metric(
        "Indexed Images",
        health.get("indexed_images", 0)
    )

    health_col3.metric(
        "Device",
        health.get("device", "unknown").upper()
    )

except Exception as error:
    st.error(f"API unavailable at {API_URL}")
    st.warning(
        "The Render backend may be starting or waking up. "
        "Wait briefly and refresh the page."
    )
    st.caption(str(error))
    st.stop()


# --------------------------------------------------
# SIDEBAR: IMAGE INDEXING
# --------------------------------------------------

with st.sidebar:

    st.header("Image Index")

    st.metric(
        "Indexed images",
        health.get("indexed_images", 0)
    )

    st.caption(
        f"{health.get('detector_backend', 'unknown')} + "
        f"{health.get('encoder_backend', 'unknown')} | "
        f"{health.get('device', 'unknown')} | "
        f"{health.get('vector_backend', 'unknown')}"
    )

    upload = st.file_uploader(
        "Upload and index an image",
        type=["jpg", "jpeg", "png", "webp"],
        key="visual_search_upload"
    )

    if upload and st.button(
        "Index Upload",
        type="primary",
        width="stretch"
    ):

        try:
            with st.spinner(
                "Detecting objects and generating CLIP embedding..."
            ):

                response = httpx.post(
                    f"{API_URL}/v1/index/upload",
                    files={
                        "file": (
                            upload.name,
                            upload.getvalue(),
                            upload.type
                        )
                    },
                    timeout=240
                )

            if response.is_success:
                st.success("Image indexed successfully!")
                st.rerun()

            else:
                st.error(response.text)

        except Exception as error:
            st.error(f"Image indexing failed: {error}")


# --------------------------------------------------
# SEMANTIC SEARCH
# --------------------------------------------------

st.subheader("Search Products and Images")

query = st.text_input(
    "Semantic search query",
    placeholder=(
        "Example: people cycling in a city, "
        "a dog on the beach, food on a table..."
    )
)


# --------------------------------------------------
# YOLO OBJECT CLASSES
# --------------------------------------------------

try:
    classes_response = httpx.get(
        f"{API_URL}/v1/classes",
        timeout=120
    )

    classes_response.raise_for_status()
    available_classes = classes_response.json()

except Exception:
    available_classes = []


with st.expander(
    "Object Detection Constraints",
    expanded=True
):

    selected_classes = st.multiselect(
        "Select YOLO object classes",
        available_classes
    )

    object_mode = st.radio(
        "Combine object filters",
        ["all", "any"],
        horizontal=True
    )

    constraints = []

    if selected_classes:

        columns = st.columns(len(selected_classes))

        for column, label in zip(
            columns,
            selected_classes,
            strict=True
        ):

            with column:

                minimum = st.number_input(
                    f"Minimum {label}",
                    min_value=0,
                    max_value=100,
                    value=1,
                    key=f"min-{label}"
                )

                maximum_enabled = st.checkbox(
                    f"Cap {label}",
                    key=f"cap-{label}"
                )

                maximum = (
                    st.number_input(
                        f"Maximum {label}",
                        min_value=int(minimum),
                        max_value=100,
                        value=int(minimum),
                        key=f"max-{label}"
                    )
                    if maximum_enabled
                    else None
                )

                constraints.append({
                    "label": label,
                    "min_count": minimum,
                    "max_count": maximum
                })


# --------------------------------------------------
# SEARCH SETTINGS
# --------------------------------------------------

left, middle, right = st.columns(3)

top_k = left.slider(
    "Number of results",
    1,
    50,
    12
)

semantic_weight = middle.slider(
    "Semantic weight",
    0.0,
    1.0,
    0.75,
    0.05
)

annotated = right.toggle(
    "Draw YOLO detection boxes",
    value=True
)


# --------------------------------------------------
# SEARCH EXECUTION
# --------------------------------------------------

if st.button(
    "Search Images",
    type="primary",
    width="stretch"
):

    if not query and not constraints:

        st.warning(
            "Enter a search query or select an object constraint."
        )

    else:

        try:
            with st.spinner(
                "Searching FAISS and applying YOLO object filters..."
            ):

                response = httpx.post(
                    f"{API_URL}/v1/search",
                    json={
                        "query": query,
                        "objects": constraints,
                        "object_mode": object_mode,
                        "top_k": top_k,
                        "semantic_weight": semantic_weight
                    },
                    timeout=240
                )

            if not response.is_success:

                st.error(response.text)

            else:

                payload = response.json()

                st.caption(
                    f"{len(payload['hits'])} results from "
                    f"{payload['total_candidates']} candidates | "
                    f"{payload['latency_ms']:.1f} ms | "
                    f"{payload['vector_backend']}"
                )

                if not payload["hits"]:

                    st.info("No matching images found.")

                else:

                    grid = st.columns(3)

                    for index, hit in enumerate(payload["hits"]):

                        with grid[index % 3]:

                            image_url = (
                                f"{API_URL}{hit['image_url']}"
                                f"?annotated="
                                f"{'true' if annotated else 'false'}"
                            )

                            st.image(
                                image_url,
                                width="stretch"
                            )

                            st.markdown(
                                f"**{hit['filename']}**"
                            )

                            st.caption(
                                f"Hybrid: {hit['score']:.3f} | "
                                f"Semantic: {hit['semantic_score']:.3f} | "
                                f"Objects: {hit['object_score']:.3f}"
                            )

                            st.json(
                                hit["object_counts"],
                                expanded=False
                            )

        except Exception as error:
            st.error(f"Search failed: {error}")


# --------------------------------------------------
# SYSTEM ARCHITECTURE
# --------------------------------------------------

with st.expander("System Architecture"):

    st.markdown("""
    ### Technologies Used

    - **TensorFlow / MobileNetV2:** Product image classification.
    - **YOLO11:** Object detection and object counting.
    - **OpenCLIP:** Text and image feature extraction.
    - **FAISS:** Similarity-based image retrieval.
    - **FastAPI:** Backend API services.
    - **Streamlit:** Interactive user interface.
    - **SQLite:** Image metadata storage.

    ### Working Process

    1. Upload a product image.
    2. TensorFlow predicts its product category.
    3. YOLO detects objects in indexed images.
    4. OpenCLIP generates image and text embeddings.
    5. FAISS retrieves visually similar images.
    6. The system combines semantic similarity and object constraints.
    """)

st.divider()

st.caption(
    "VisualSearch AI | AI-Powered Visual Product Search and Classification"
)
