import cv2
import mediapipe as mp
import math
import time

# -----------------------------
# Mediapipe Setup
# -----------------------------
mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

# -----------------------------
# Variables
# -----------------------------
eye_contact = "Looking Away"
blink_count = 0
blinking = False
head_pose = "Straight"

start_time = time.time()
confidence = 50
level = "Average"

# -----------------------------
# Helper Function
# -----------------------------
def distance(p1, p2):
    return math.sqrt((p1.x-p2.x)**2 + (p1.y-p2.y)**2)

# -----------------------------
# Main Loop
# -----------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb)

    smile_text = "No"
    blink_text = "Open"

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            mp.solutions.drawing_utils.draw_landmarks(
                frame,
                face_landmarks,
                mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_tesselation_style()
            )

            lm = face_landmarks.landmark

            # -----------------------------
            # Eye Contact Detection
            # -----------------------------
            left_iris = lm[468]
            right_iris = lm[473]

            left_eye_left = lm[33]
            left_eye_right = lm[133]

            iris_center = (left_iris.x + right_iris.x) / 2
            eye_center = (left_eye_left.x + left_eye_right.x) / 2

            difference = abs(iris_center - eye_center)

            if difference < 0.06:
                eye_contact = "Looking at Camera"
            else:
                eye_contact = "Looking Away"

            # -----------------------------
            # Head Pose Detection
            # -----------------------------
            nose = lm[1]
            left_face = lm[234]
            right_face = lm[454]
            forehead = lm[10]
            chin = lm[152]

            face_center = (left_face.x + right_face.x) / 2
            x_diff = nose.x - face_center

            face_middle = (forehead.y + chin.y) / 2
            y_diff = nose.y - face_middle

            if x_diff < -0.03:
                head_pose = "Looking Left"
            elif x_diff > 0.03:
                head_pose = "Looking Right"
            elif y_diff < -0.05:
                head_pose = "Looking Up"
            elif y_diff > 0.05:
                head_pose = "Looking Down"
            else:
                head_pose = "Straight"

            # -----------------------------
            # Blink Detection
            # -----------------------------
            top = lm[159]
            bottom = lm[145]
            left = lm[33]
            right = lm[133]

            vertical = distance(top, bottom)
            horizontal = distance(left, right)

            ear = vertical / horizontal

            if ear < 0.16:

                blink_text = "Blink"

                if not blinking:
                    blink_count += 1
                    blinking = True

            else:
                blinking = False

            # -----------------------------
            # Smile Detection
            # -----------------------------
            left_mouth = lm[61]
            right_mouth = lm[291]
            upper_lip = lm[13]
            lower_lip = lm[14]

            mouth_width = distance(left_mouth, right_mouth)
            mouth_height = distance(upper_lip, lower_lip)

            smile_ratio = mouth_width / mouth_height

            if smile_ratio > 3.6:
                smile_text = "Yes"

            # -----------------------------
            # Confidence Score
            # -----------------------------
            confidence = 50

            if eye_contact == "Looking at Camera":
                confidence += 20

            if smile_text == "Yes":
                confidence += 10

            if head_pose == "Straight":
                confidence += 15

            if blink_text == "Open":
                confidence += 5

            confidence = min(confidence, 100)

            if confidence >= 90:
                level = "Excellent"
            elif confidence >= 75:
                level = "Good"
            elif confidence >= 60:
                level = "Average"
            else:
                level = "Needs Improvement"

            elapsed_time = int(time.time() - start_time)
            minutes = elapsed_time // 60
            seconds = elapsed_time % 60
            # -----------------------------
            # Display
            # -----------------------------

            cv2.putText(frame,
                        f"Blink Count : {blink_count}",
                        (20,40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0,255,0),
                        2)

            cv2.putText(frame,
                        f"Eyes : {blink_text}",
                        (20,80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255,255,0),
                        2)

            cv2.putText(frame,
                        f"Smile : {smile_text}",
                        (20,120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0,255,255),
                        2)

            cv2.putText(frame,
                        f"Smile Ratio : {smile_ratio:.2f}",
                        (20,160),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255,255,255),
                        2)

            cv2.putText(frame,
                        f"Eye : {eye_contact}",
                        (20,200),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255,0,255),
                        2)

            cv2.putText(frame,
                        f"Head : {head_pose}",
                        (20,240),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0,165,255),
                        2)

            cv2.putText(frame,
                        f"Confidence : {confidence}%",
                        (20,280),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0,255,0),
                        2)

            cv2.putText(frame,
                        f"Level : {level}",
                        (20,320),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255,0,0),
                        2)

            cv2.putText(frame,
                        f"Time : {minutes:02}:{seconds:02}",
                        (20,360),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255,255,255),
                        2)

            # -----------------------------
            # Confidence Progress Bar
            # -----------------------------
            cv2.rectangle(frame, (20, 400), (220, 425), (255,255,255), 2)
            cv2.rectangle(frame, (20, 400), (20 + confidence*2, 425), (0,255,0), -1)

            # -----------------------------
            # AI Feedback
            # -----------------------------
            feedback = "Excellent Interview!"

            if confidence < 60:
                feedback = "Maintain eye contact"
            elif smile_text == "No":
                feedback = "Smile a little more"
            elif head_pose != "Straight":
                feedback = "Keep your head straight"

            cv2.putText(frame,
                        f"Feedback : {feedback}",
                        (20,460),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0,255,255),
                        2)

    cv2.imshow("AI Interview Readiness Analyzer", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
print("\n========== INTERVIEW REPORT ==========")
print(f"Interview Time : {minutes:02}:{seconds:02}")
print(f"Confidence Score : {confidence}%")
print(f"Performance Level : {level}")
print(f"Blink Count : {blink_count}")
print(f"Eye Contact : {eye_contact}")
print(f"Head Position : {head_pose}")
print(f"Smile : {smile_text}")

print("\nAI Feedback:")

if confidence >= 90:
    print("✔ Excellent confidence.")
elif confidence >= 75:
    print("✔ Good confidence. Keep it up!")
elif confidence >= 60:
    print("✔ Average confidence. Improve eye contact and posture.")
else:
    print("✔ Needs Improvement. Practice more.")

if eye_contact == "Looking Away":
    print("✔ Maintain eye contact with the camera.")

if head_pose != "Straight":
    print("✔ Keep your head straight during interviews.")

if smile_text == "No":
    print("✔ Smile naturally to appear more friendly.")

print("======================================")
cap.release()
cv2.destroyAllWindows()