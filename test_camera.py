
import cv2

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Webcam not detected")
else:
    print("Webcam started successfully!")

    while True:
        success, frame = camera.read()

        if not success:
            break
        cv2.imshow("My First Webcam Test", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

camera.release()
cv2.destroyAllWindows()
