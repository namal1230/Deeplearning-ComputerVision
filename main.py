import cv2
import tempfile
import os
from deepface import DeepFace

# Open webcam
camera = cv2.VideoCapture(0)

# Face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

frame_count = 0
recognized_name = "Unknown"

while True:

    ret, frame = camera.read()

    if not ret:
        break

    frame_count += 1

    # Run recognition every 15 frames
    if frame_count % 15 == 0:

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50)
        )

        # Only run DeepFace if a face is detected
        if len(faces) > 0:

            try:

                # Smaller image = faster processing
                small_frame = cv2.resize(frame, (320, 240))

                temp_file = tempfile.NamedTemporaryFile(
                    suffix=".jpg",
                    delete=False
                )

                temp_path = temp_file.name
                temp_file.close()

                cv2.imwrite(temp_path, small_frame)

                results = DeepFace.find(
                    img_path=temp_path,
                    db_path="known_faces",
                    model_name="Facenet",
                    enforce_detection=False,
                    silent=True
                )

                if len(results) > 0 and not results[0].empty:

                    identity = results[0].iloc[0]["identity"]

                    recognized_name = os.path.splitext(
                        os.path.basename(identity)
                    )[0]

                else:
                    recognized_name = "Unknown"

                # Delete temp image
                os.remove(temp_path)

            except Exception as e:
                print("Recognition Error:", e)

    # Draw detected faces
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            recognized_name,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow("AI Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()