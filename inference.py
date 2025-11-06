import logging
from ultralyticsplus import YOLO, render_result

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

logger.info("Starting pothole detection inference...")

# load model
logger.info("Loading YOLO model: keremberke/yolov8n-pothole-segmentation")
model = YOLO("keremberke/yolov8n-pothole-segmentation")
logger.info("Model loaded successfully")

# set model parameters
logger.info("Configuring model parameters...")
model.overrides["conf"] = 0.50  # NMS confidence threshold
model.overrides["iou"] = 0.45  # NMS IoU threshold
model.overrides["agnostic_nms"] = False  # NMS class-agnostic
model.overrides["max_det"] = 1000  # maximum number of detections per image
logger.info(
    "Model parameters configured: conf=0.25, iou=0.45, agnostic_nms=False, max_det=1000"
)

# set image
image = "https://t3.ftcdn.net/jpg/02/01/41/92/360_F_201419237_YkYllKIEwJYpm4RfY1TSuBOqvfSAmXkB.jpg"
logger.info(f"Input image URL: {image}")

# perform inference
logger.info("Starting inference on the image...")
results = model.predict(image)
logger.info("Inference completed successfully")

# observe results
logger.info("Processing and displaying results...")
print("Detection boxes:")
print(results[0].boxes)
logger.info(
    f"Number of detections: {len(results[0].boxes) if results[0].boxes is not None else 0}"
)

print("Segmentation masks:")
print(results[0].masks)
logger.info(
    f"Number of masks: {len(results[0].masks) if results[0].masks is not None else 0}"
)

logger.info("Generating visualization...")
render = render_result(model=model, image=image, result=results[0])
logger.info("Displaying results window...")
render.show()
logger.info("Inference process completed successfully!")
