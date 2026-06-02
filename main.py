import cv2
from cvzone.HandTrackingModule import HandDetector
import cvzone
import numpy as np

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

detector = HandDetector(detectionCon=0.8)
colorR = (255, 0, 255)

cx, cy, w, h = 100, 100, 200, 200


class DragRect():
    def __init__(self, posCenter, size=[200, 200]):
        self.posCenter = posCenter
        self.size = size

    def update(self, cursor):
        cx, cy = self.posCenter
        w, h = self.size

        # Jika ujung jari telunjuk berada di dalam area kotak
        if cx - w // 2 < cursor[0] < cx + w // 2 and \
                cy - h // 2 < cursor[1] < cy + h // 2:
            self.posCenter = cursor


# Membuat 5 kotak
rectList = []
for x in range(5):
    rectList.append(DragRect([x * 250 + 150, 150]))


while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)

    # Deteksi tangan
    hands, img = detector.findHands(img)
    lmList = hands[0]['lmList'] if hands else []

    if lmList:
        # Hitung jarak antara ujung telunjuk (8) dan ujung jari tengah (12)
        l, _, _ = detector.findDistance(
            lmList[8][:2],
            lmList[12][:2],
            img
        )

        print(l)

        # Jika kedua jari berdekatan, aktifkan drag
        if l < 30:
            # HANYA ambil x dan y, jangan ambil z
            cursor = lmList[8][:2]

            # Update posisi kotak
            for rect in rectList:
                rect.update(cursor)

    # Membuat layer transparan
    imgNew = np.zeros_like(img, np.uint8)

    for rect in rectList:
        cx, cy = rect.posCenter
        w, h = rect.size

        cv2.rectangle(
            imgNew,
            (cx - w // 2, cy - h // 2),
            (cx + w // 2, cy + h // 2),
            colorR,
            cv2.FILLED
        )

        cvzone.cornerRect(
            imgNew,
            (cx - w // 2, cy - h // 2, w, h),
            20,
            rt=0
        )

    # Menggabungkan gambar asli dengan layer transparan
    out = img.copy()
    alpha = 0.5
    mask = imgNew.astype(bool)
    out[mask] = cv2.addWeighted(
        img,
        alpha,
        imgNew,
        1 - alpha,
        0
    )[mask]

    cv2.imshow("Image", out)

    # Tekan Q untuk keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()