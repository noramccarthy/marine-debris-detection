# Marine Debris Detection

## Project Overview
The application is an AI powered marine debris detection application designed to identify trash in underwater images. 

YOLO object detection model identifies different types of marine debris, including plastic bottles, plastic bags, and fishing nets. It also calculates confidence scores for each detection and generates visualizations to summarize the results.

A Hugging Face language model is used to interpret the detection results and generate a short environmental report.

## Technologies Used

- **Python:** Main programming language
- **PyTorch:** Deep learning framework
- **YOLO11n:** Object detection model used to identify marine debris
- **CNNs:** Used by the object detection model to extract visual features and recognize objects
- **Hugging Face Transformers:** Loads the Qwen3 language model locally
- **Qwen3-1.7B:** Generates environmental reports based on the detection results
- **OpenCV:** Processes images and saves annotated detection images
- **Matplotlib:** Creates visualizations of detection confidence and object counts

## Deep Learning Concepts

### 1. Convolutional Neural Networks (CNNs)

The project uses YOLO11n, a pretrained object detection model with a convolution-based visual feature extraction architecture.

CNNs are commonly used in image recognition because they can identify visual patterns such as edges, shapes, textures, and more complex features.

the CNN-based detection model analyzes underwater images to identify marine debris. Unlike traditional image classification, object detection can identify multiple objects within a single image and determine their locations using bounding boxes.

The model returns:

Detected object categories.

Confidence scores for each detection.

Bounding box coordinates showing where each object appears in the image.

The model is fine-tuned using an annotated underwater debris dataset.

2. Transformer Models

The project also uses Qwen3-1.7B, a pretrained language model loaded through Hugging Face Transformers.

Unlike the CNN, which analyzes image data, the Transformer processes text. It receives the structured detection results from YOLO and generates an environmental report.

The prompt provides the model with a specific role, instructions, and structured detection data. This helps keep the generated report focused on the objects identified by the computer vision model.

Prompt Engineering

The language model uses a structured prompt with two components:

System Prompt:

Defines the model's role as a marine conservation analyst and provides instructions for interpreting detection results.

The instructions include:

Only discuss objects included in the detection results.

Do not invent environmental conditions or locations.

Consider confidence scores when interpreting detections.

Distinguish visual observations from potential environmental concerns.

Suggest practical cleanup and monitoring priorities.

User Prompt:

Provides the detection results in JSON format, including object categories, confidence scores, and bounding box coordinates.

The model uses this information to generate a report with four sections:

Image Findings

Detection Confidence

Potential Environmental Concerns

Recommended Actions

Using a structured prompt helps reduce unrelated or unsupported responses and keeps the generated report relevant to the actual image analysis.

Application Workflow

Image Input: The user provides an underwater image.

Object Detection: YOLO analyzes the image and identifies potential marine debris.

Confidence Scoring: Each detection receives a confidence score and a descriptive confidence level.

Detection Summary: The application counts the number of detected objects in each category.

Data Visualization: Matplotlib generates graphs showing detection confidence and the number of objects identified in each category.

Environmental Report: Qwen3 receives the structured detection results and generates a report.

Save Results: The application saves the annotated image, detection information, visualizations, and environmental report.


## Installation

1. Clone or download the project

Navigate to the project directory:

cd marine-debris-detector

2. Install dependencies

pip install -r requirements.txt

3. Prepare the dataset

The YOLO training script expects the dataset to be organized in YOLO format.

The dataset must contain training and validation images along with their corresponding object annotations.

Update dataset/data.yaml to match the dataset location and actual object categories.

Example:

path: dataset

train: images/train
val: images/val

names:
  0: plastic_bottle
  1: plastic_bag
  2: fishing_net
  3: plastic_debris

The class names and IDs must match the dataset annotations.

4. Train the object detection model

Run:

python train.py

The training script fine-tunes a pretrained YOLO11n model using the marine debris dataset.

After training, copy the best model checkpoint into:

models/best.pt

5. Run the application

Provide the path to an underwater image:

python main.py --image underwater_image.jpg

The application will process the image, identify potential debris, generate visualizations, and create an environmental report.

Output

OceanWatch generates several outputs for each analyzed image:

Annotated Image: The original image with bounding boxes and detected object labels.

Detection Confidence: Confidence scores and descriptive confidence levels for each detected object.

Matplotlib Visualizations: Bar charts showing detection confidence and the number of objects in each category.

JSON Results: Structured detection information, including object names, confidence scores, and bounding box coordinates.

Environmental Report: A text report generated by Qwen3 describing the image findings, potential environmental concerns, and recommended actions.

All results are saved in the results/ directory.

Limitations and Future Improvements

The accuracy of the application depends on the quality and variety of the underwater training dataset. Underwater environments can have challenging lighting, visibility, and image quality, which may affect object detection.

The confidence scores represent the model's prediction confidence and do not guarantee that a detection is correct. The generated environmental report also depends on the accuracy of the detection results.

Potential future improvements include:

Expanding the number of marine debris categories.

Improving detection accuracy with additional underwater training images.

Tracking debris across multiple images.

Comparing debris detections across survey locations and time periods.

Developing a dashboard for visualizing marine pollution data.

Project Goal

The overall goal of OceanWatch is to demonstrate how CNN-based object detection and Transformer-based language models can work together to analyze underwater images and communicate useful information about marine debris.