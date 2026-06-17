# AI Face Recognition with DeepFace

A real-time face recognition application using OpenCV and DeepFace that identifies faces from a webcam feed and compares them against a database of known faces.

## Features

- **Real-time Face Detection**: Uses Haar Cascade classifier for efficient face detection
- **Face Recognition**: Leverages DeepFace with FaceNet model for accurate face identification
- **Performance Optimized**: Processes recognition every 15 frames and resizes images for faster computation
- **Live Display**: Shows detected faces with bounding boxes and recognized names on video stream

## Requirements

- Python 3.7+
- OpenCV (`cv2`)
- DeepFace
- A webcam connected to your system

## Installation

1. Clone the repository:
```bash
git clone https://github.com/namal1230/Deeplearning-ComputerVision.git
cd Deeplearning-ComputerVision
```

2. Install required packages:
```bash
pip install opencv-python deepface tensorflow
```

3. Create a `known_faces` directory in the project root and add face images:
```bash
mkdir known_faces
# Add your reference face images here
```

## Usage

Run the main script:
```bash
python main.py
```

The application will:
1. Open your webcam
2. Detect faces in real-time
3. Compare detected faces with images in the `known_faces` directory
4. Display recognized names or "Unknown" on the video feed

Press `q` to quit the application.

## How It Works

1. **Face Detection**: Uses OpenCV's Haar Cascade classifier to detect faces in each frame
2. **Periodic Recognition**: Runs face recognition every 15 frames to balance accuracy and performance
3. **Image Optimization**: Resizes frames to 320x240 for faster processing
4. **Database Matching**: Uses DeepFace with FaceNet model to find matches in the `known_faces` directory
5. **Display**: Draws rectangles around detected faces and displays the recognized name

## Project Structure

```
Deeplearning-ComputerVision/
├── main.py              # Main face recognition script
├── known_faces/         # Directory containing reference face images
└── README.md           # This file
```

## Configuration

You can customize the following parameters in `main.py`:

- `scaleFactor`: How much the image size is reduced at each image pyramid level (default: 1.1)
- `minNeighbors`: How many neighbors each candidate rectangle should have (default: 5)
- `minSize`: Minimum face size to detect (default: (50, 50))
- `model_name`: DeepFace model to use (default: "Facenet")
- Frame processing frequency (default: every 15 frames)

## Notes

- The application uses temporary files for processing and automatically cleans them up
- Error handling is included to manage recognition failures gracefully
- The first time you run the app, DeepFace may download required models (~300MB)

## Troubleshooting

- **No face detection**: Ensure adequate lighting and that your face is clearly visible
- **Slow performance**: Reduce the frame resolution or increase the frame skip interval
- **Unknown faces**: Add more reference images to the `known_faces` directory

## License

This project is open source. Feel free to use and modify it as needed.
