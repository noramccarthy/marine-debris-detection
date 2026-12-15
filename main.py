import os
import json
import cv2
from collections import Counter
from ultralytics import YOLO
from transformers import pipeline
from huggingface_hub import hf_hub_download

# CONFIGURATION
MODEL_PATH = "yolo11n.pt"
RESULTS_DIR = "results"

# Hugging Face credentials are stored as environment variables
HF_TOKEN = os.getenv("HF_TOKEN")
HF_MODEL = os.getenv("HF_MODEL")

# Minimum confidence required to keep a detection.
CONFIDENCE_THRESHOLD = 0.30


# ==================================================
# MODEL LOADING
# ==================================================

def load_detection_model():
    """Download and load the pretrained marine trash detector."""

    print("Loading pretrained marine trash detection model...")

    model_path = hf_hub_download(
        repo_id="FathomNet/trash-detector",
        filename="trash_mbari_09072023_640imgsz_50epochs_yolov8.pt"
    )

    model = YOLO(model_path)

    print("Model loaded successfully!")

    return model


def load_language_model():
    """Load the pretrained Qwen language model."""

    print("\nLoading Qwen language model...")

    generator = pipeline(
        "text-generation",
        model="Qwen/Qwen3-1.7B",
    )

    print("Qwen model loaded successfully!")

    return generator

# ==================================================
# OBJECT DETECTION
# ==================================================
def detect_marine_trash(model, image_path):
    """Detect marine objects in an underwater image."""

    print("\nProcessing underwater image...")

    results = model.predict(
        source=image_path,
        conf=CONFIDENCE_THRESHOLD,
        verbose=False
    )

    detections = []

    for result in results:
        for box in result.boxes:

            # Extract detection information.
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            class_name = model.names[class_id]

            # Extract bounding box coordinates.
            coordinates = box.xyxy[0].tolist()


            detection = {
                "object": class_name,
                "confidence": round(confidence, 3),
                "confidence_percentage": round(
                    confidence * 100, 1
                ),
                "bounding_box": [
                    round(value, 2)
                    for value in coordinates
                ]
            }

            detections.append(detection)

            print(
                f"[DETECTED] {class_name} | "
                f"Confidence: {confidence:.1%} | "
            )

    print(f"\nTotal detections: {len(detections)}")

    return results, detections

# ==================================================
# DETECTION SUMMARY
# ==================================================

def summarize_detections(detections):
    """
    Count the number of detected objects in each category
    """

    summary = Counter(
        detection["object"]
        for detection in detections
    )

    print("\nDetection Summary:")

    if not summary:
        print("No marine debris detected.")

    for object_name, count in summary.items():

        print(
            f"  {object_name}: {count}"
        )

    return dict(summary)

# ==================================================
# ENVIRONMENTAL REPORT GENERATION
# ==================================================

def generate_environmental_report(detections, generator):
    """Generate an environmental report from YOLO detections."""

    print("\nGenerating environmental report...")

    system_prompt = """
    You are an environmental monitoring assistant
    specializing in marine pollution.

    Analyze only the information provided.

    Important rules:
    - Do not assume all trash is plastic.
    - Do not invent environmental conditions.
    - Do not claim that marine animals are present or harmed.
    - Do not interpret confidence scores as pollution severity.
    - Clearly distinguish detected objects from potential concerns.

    Provide a concise, factual environmental report.
    """

    user_prompt = f"""

    Analyze these underwater object detection results:

    {detections}

    Organize your response

    Detection Summary:
        Describe the objects detected and their confidence scores.
    """

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    prompt = generator.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    response = generator(
        prompt,
        max_new_tokens=300,
        do_sample=False,
        return_full_text=False
    )

    report = response[0]["generated_text"].strip()
    print("\nEnvironmental Report")
    print("-" * 40)

    return report


def save_results(image_path, results, detections, report):
    """
    Save the annotated image, detection information, and generated environmental report.
    """

    os.makedirs(RESULTS_DIR, exist_ok=True)

    image_name = os.path.splitext(
        os.path.basename(image_path)
    )[0]

    # Save annotated image
    annotated_image = results[0].plot()

    image_output = os.path.join(
        RESULTS_DIR,
        f"{image_name}_detected.jpg"
    )

    cv2.imwrite(image_output, annotated_image)

    # Save detection results and report as JSON
    output_data = {
        "image": image_path,
        "total_detections": len(detections),
        "detections": detections,
        "environmental_report": report
    }

    json_output = os.path.join(
        RESULTS_DIR,
        f"{image_name}_report.json")

    with open(json_output, "w", encoding="utf-8") as file:
        json.dump(output_data, file, indent=4)

    # Save report as a readable text file
    report_output = os.path.join(
        RESULTS_DIR,
        f"{image_name}_report.txt"
    )

    with open(report_output, "w", encoding="utf-8") as file:
        file.write(report)

    print("\nResults saved successfully.")
    print(f"Annotated image: {image_output}")
    print(f"JSON results: {json_output}")
    print(f"Text report: {report_output}")


def main():
    print("=" * 40)
    print("MARINE TRASH DETECTION")
    print("=" * 40)
    
    # Load both pretrained models
    detection_model = load_detection_model()
    language_model = load_language_model()

    # Get image from user
    image_path = input("\nEnter underwater image path: ")

    # Detect marine objects
    results, detections = detect_marine_trash(detection_model,image_path)

    # Display annotated image
    results[0].show()

    # Generate environmental report
    report = generate_environmental_report(detections, language_model)
    print(report)

    save_results(image_path, results, detections, report)

if __name__ == "__main__":
    main()
