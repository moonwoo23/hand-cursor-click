import cv2
import mediapipe as mp
import pyautogui
import time
import math


# =========================
# 기본 설정
# =========================

pyautogui.FAILSAFE = False

screen_w, screen_h = pyautogui.size()

cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils


# =========================
# 클릭 관련 변수
# =========================

last_x = None
last_y = None

still_start_time = None

MOVE_THRESHOLD = 15      # px (이 이상 움직이면 리셋)
CLICK_TIME = 1.0         # 초
DOUBLE_CLICK_TIME = 2.0 # 초

clicked = False
double_clicked = False


# =========================
# 메인 루프
# =========================

print("ESC 종료 / 1초 정지=클릭 / 2초 정지=더블클릭")

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)


    info_text = "No hand"


    if result.multi_hand_landmarks:

        for hand in result.multi_hand_landmarks:

            index_tip = hand.landmark[8]

            cam_x = int(index_tip.x * w)
            cam_y = int(index_tip.y * h)

            screen_x = int(index_tip.x * screen_w)
            screen_y = int(index_tip.y * screen_h)

            # 마우스 이동
            pyautogui.moveTo(screen_x, screen_y, duration=0)

            now = time.time()


            # 첫 좌표 저장
            if last_x is None:
                last_x = screen_x
                last_y = screen_y
                still_start_time = now


            # 이동량 계산
            dist = math.sqrt(
                (screen_x - last_x)**2 +
                (screen_y - last_y)**2
            )


            # 충분히 움직였으면 리셋
            if dist > MOVE_THRESHOLD:

                still_start_time = now
                clicked = False
                double_clicked = False

                info_text = "Moving"


            else:
                # 거의 안 움직임
                elapsed = now - still_start_time


                if elapsed >= DOUBLE_CLICK_TIME and not double_clicked:

                    pyautogui.doubleClick()
                    double_clicked = True
                    clicked = True

                    info_text = "Double Click!"


                elif elapsed >= CLICK_TIME and not clicked:

                    pyautogui.click()
                    clicked = True

                    info_text = "Click!"


                else:
                    info_text = f"Hold: {elapsed:.1f}s"


            last_x = screen_x
            last_y = screen_y


            # 시각화
            cv2.circle(frame, (cam_x, cam_y), 10, (0,255,0), -1)

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )


    # =========================
    # 화면 표시
    # =========================

    cv2.putText(
        frame,
        "1s=Click | 2s=Double Click",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0,0,255),
        2
    )

    cv2.putText(
        frame,
        info_text,
        (20,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255,0,0),
        2
    )


    cv2.imshow("Hand Cursor Click Control", frame)


    # ESC 종료
    if cv2.waitKey(1) == 27:
        break


# =========================
# 종료 처리
# =========================

cap.release()
cv2.destroyAllWindows()
hands.close()
