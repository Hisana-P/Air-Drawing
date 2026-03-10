import mediapipe as mp
import cv2
import numpy as np


mphands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hand = mphands.Hands()

video = cv2.VideoCapture(0)

canvas = None
prev_x, prev_y = 0, 0

while True:
    success, img = video.read()
    img = cv2.flip(img, 1)

    h, w, c = img.shape

    if canvas is None:
        canvas = np.zeros_like(img)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hand.process(img_rgb)

    lmlist = []

    if result.multi_hand_landmarks:
        for hands in result.multi_hand_landmarks:

            for id, lm in enumerate(hands.landmark):
                cx = int(lm.x * w)
                cy = int(lm.y * h)
                lmlist.append([id, cx, cy])

            if len(lmlist) == 21:

                # Finger conditions
                index_up = lmlist[8][2] < lmlist[6][2]
                middle_up = lmlist[12][2] < lmlist[10][2]
                ring_up = lmlist[16][2] < lmlist[14][2]
                pinky_up = lmlist[20][2] < lmlist[18][2]
                thumb_up = lmlist[4][1] < lmlist[3][1]

                
                x = lmlist[8][1]
                y = lmlist[8][2]

                # DRAW  (Only index up)
                if index_up and not middle_up and not ring_up and not pinky_up and not thumb_up :

                    if prev_x == 0 and prev_y == 0:
                        prev_x, prev_y = x, y

                    cv2.line(canvas, (prev_x, prev_y), (x, y),(255, 0, 255), 6)

                    prev_x, prev_y = x, y

                    cv2.putText(img, "DRAW MODE",(10, 40),cv2.FONT_HERSHEY_COMPLEX,1, (255, 0, 255), 2)

                #  STOP  (Index + Middle up)
                elif index_up and middle_up and not ring_up and not pinky_up and not thumb_up:

                    prev_x, prev_y = 0, 0

                    cv2.putText(img, "STOP MODE",(10, 40),cv2.FONT_HERSHEY_COMPLEX,1, (0, 0, 255), 2)

                #  CLEAN  (All fingers up)
                elif index_up and middle_up and ring_up and pinky_up and thumb_up:

                    canvas = np.zeros_like(img)
                    prev_x, prev_y = 0, 0

                    cv2.putText(img, "CLEAN MODE",(10, 40),cv2.FONT_HERSHEY_COMPLEX,1, (255, 0, 0), 2)

            mp_drawing.draw_landmarks(img, hands, mphands.HAND_CONNECTIONS)

    img = cv2.add(img, canvas)
    cv2.imshow("AIR DRAWING", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
video.release()
cv2.destroyAllWindows()
